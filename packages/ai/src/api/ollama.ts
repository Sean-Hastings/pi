import { calculateCost } from "../models.ts";
import type {
	AssistantMessage,
	Context,
	Message,
	Model,
	SimpleStreamOptions,
	StreamFunction,
	StreamOptions,
	TextContent,
	ThinkingContent,
	ToolCall,
} from "../types.ts";
import { AssistantMessageEventStream } from "../utils/event-stream.ts";
import { headersToRecord } from "../utils/headers.ts";
import { parseStreamingJson } from "../utils/json-parse.ts";
import { getPiUserAgent } from "../utils/pi-user-agent.ts";
import { createAbortError, retryProviderRequest } from "../utils/provider-retry.ts";
import { sanitizeSurrogates } from "../utils/sanitize-unicode.ts";
import { uuidv7 } from "../utils/uuid.ts";
import { getJsonSchemaToolParameters } from "./constrained-sampling.ts";
import { buildBaseOptions } from "./simple-options.ts";
import { transformMessages } from "./transform-messages.ts";

export type OllamaOptions = StreamOptions & { think?: boolean; toolChoice?: "auto" | "none" };

type OllamaChatMessage = {
	role: "system" | "user" | "assistant" | "tool";
	content?: string;
	thinking?: string;
	tool_name?: string;
	tool_calls?: Array<{
		id?: string;
		type: "function";
		index?: number;
		function: { name: string; arguments: Record<string, unknown> };
	}>;
};

type OllamaStreamToolCall = {
	id?: string;
	index?: number;
	function?: {
		name?: string;
		index?: number;
		arguments?: string | Record<string, unknown>;
	};
};

type OllamaStreamRecord = {
	message?: {
		content?: string;
		thinking?: string;
		tool_calls?: OllamaStreamToolCall[];
	};
	done?: boolean;
	done_reason?: string;
	prompt_eval_count?: number;
	eval_count?: number;
};

type OllamaChatPayload = {
	model: string;
	messages: OllamaChatMessage[];
	stream: true;
	think: boolean;
	tools?: Array<{
		type: "function";
		function: { name: string; description: string; parameters: Record<string, unknown> };
	}>;
	options?: Record<string, unknown>;
};

class OllamaHttpError extends Error {
	status: number;
	headers: Headers;
	body: string;

	constructor(response: Response, body: string) {
		super(`${response.status} ${response.statusText}: ${body}`);
		this.status = response.status;
		this.headers = response.headers;
		this.body = body;
	}
}

function convertMessages(context: Context, messages: Message[]): OllamaChatMessage[] {
	const result: OllamaChatMessage[] = [];
	if (context.systemPrompt) {
		result.push({ role: "system", content: sanitizeSurrogates(context.systemPrompt) });
	}

	for (const msg of messages) {
		if (msg.role === "user") {
			const text =
				typeof msg.content === "string"
					? msg.content
					: msg.content
							.filter((part) => part.type === "text")
							.map((part) => (part.type === "text" ? part.text : ""))
							.join("\n");
			result.push({ role: "user", content: sanitizeSurrogates(text) });
			continue;
		}

		if (msg.role === "assistant") {
			const thinkingParts: string[] = [];
			const textParts: string[] = [];
			const toolCalls: OllamaChatMessage["tool_calls"] = [];
			for (const block of msg.content) {
				if (block.type === "thinking") {
					if (block.thinking.trim()) thinkingParts.push(block.thinking);
				} else if (block.type === "text") {
					if (block.text.trim()) textParts.push(block.text);
				} else if (block.type === "toolCall") {
					toolCalls.push({
						id: block.id,
						type: "function",
						index: toolCalls.length,
						function: { name: block.name, arguments: block.arguments || {} },
					});
				}
			}
			const assistant: OllamaChatMessage = { role: "assistant" };
			if (thinkingParts.length > 0) assistant.thinking = sanitizeSurrogates(thinkingParts.join("\n"));
			if (textParts.length > 0) assistant.content = sanitizeSurrogates(textParts.join("\n"));
			if (toolCalls.length > 0) assistant.tool_calls = toolCalls;
			if (assistant.thinking || assistant.content || assistant.tool_calls) result.push(assistant);
			continue;
		}

		if (msg.role === "toolResult") {
			const text =
				typeof msg.content === "string"
					? msg.content
					: msg.content
							.filter((part) => part.type === "text")
							.map((part) => (part.type === "text" ? part.text : ""))
							.join("\n");
			const prefix = msg.isError ? "[tool error] " : "";
			const body = text.trim() ? `${prefix}${text}` : prefix ? `${prefix}(no tool output)` : "(no tool output)";
			result.push({ role: "tool", tool_name: msg.toolName, content: sanitizeSurrogates(body) });
		}
	}

	return result;
}

function buildChatPayload(
	model: Model<"ollama">,
	context: Context,
	messages: Message[],
	options?: OllamaOptions,
): OllamaChatPayload {
	const payload: OllamaChatPayload = {
		model: model.id,
		messages: convertMessages(context, messages),
		stream: true,
		think: options?.think ?? false,
	};

	if (context.tools?.length && options?.toolChoice !== "none") {
		payload.tools = context.tools.map((tool) => ({
			type: "function" as const,
			function: {
				name: tool.name,
				description: tool.description,
				parameters: getJsonSchemaToolParameters(tool, false) as Record<string, unknown>,
			},
		}));
	}

	const ollamaOptions: Record<string, unknown> = {};
	if (options?.temperature !== undefined) ollamaOptions.temperature = options.temperature;
	if (options?.maxTokens !== undefined) ollamaOptions.num_predict = options.maxTokens;
	Object.assign(ollamaOptions, options?.samplingParams);
	if (Object.keys(ollamaOptions).length > 0) payload.options = ollamaOptions;

	return payload;
}

async function* readOllamaRecords(
	body: ReadableStream<Uint8Array>,
	signal?: AbortSignal,
): AsyncGenerator<OllamaStreamRecord> {
	const reader = body.getReader();
	const decoder = new TextDecoder();
	let buffer = "";
	const onAbort = () => {
		void reader.cancel().catch(() => {});
	};
	if (signal) signal.addEventListener("abort", onAbort, { once: true });

	try {
		while (true) {
			if (signal?.aborted) throw signal.reason ?? createAbortError();
			const { done, value } = await reader.read();
			buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
			buffer = buffer.replace(/\r\n/g, "\n");

			let newlineIndex = buffer.indexOf("\n");
			while (newlineIndex !== -1) {
				const line = buffer.slice(0, newlineIndex).trim();
				buffer = buffer.slice(newlineIndex + 1);
				if (line) yield JSON.parse(line) as OllamaStreamRecord;
				newlineIndex = buffer.indexOf("\n");
			}

			if (done) {
				const tail = buffer.trim();
				if (tail) yield JSON.parse(tail) as OllamaStreamRecord;
				break;
			}
		}
	} finally {
		if (signal) signal.removeEventListener("abort", onAbort);
		try {
			await reader.cancel();
		} catch {}
		try {
			reader.releaseLock();
		} catch {}
	}
}

type ToolStreamState = ToolCall & {
	contentIndex: number;
	partialArgs?: string;
	started: boolean;
};

function normalizeTerminalContent(content: AssistantMessage["content"]): void {
	for (let i = 0; i < content.length; i++) {
		const block = content[i];
		if (block?.type !== "toolCall") continue;
		const state = block as ToolStreamState;
		content[i] = {
			type: "toolCall",
			id: state.id,
			name: state.name,
			arguments: state.partialArgs
				? parseStreamingJson<Record<string, unknown>>(state.partialArgs)
				: state.arguments,
		};
	}
}

async function consumeOllamaStream(
	model: Model<"ollama">,
	output: AssistantMessage,
	stream: AssistantMessageEventStream,
	records: AsyncIterable<OllamaStreamRecord>,
): Promise<void> {
	// min-scope: Ollama streams thinking before content within each NDJSON record; no runtime
	// evidence of cross-record content-before-thinking reordering, so no cross-record buffer.
	let currentBlock: TextContent | ThinkingContent | null = null;
	const blocks = output.content;
	const blockIndex = () => blocks.length - 1;
	const toolStates = new Map<number, ToolStreamState>();
	let sawDone = false;

	const finishCurrentBlock = () => {
		if (!currentBlock) return;
		if (currentBlock.type === "text") {
			stream.push({
				type: "text_end",
				contentIndex: blockIndex(),
				content: currentBlock.text,
				partial: output,
			});
		} else {
			stream.push({
				type: "thinking_end",
				contentIndex: blockIndex(),
				content: currentBlock.thinking,
				partial: output,
			});
		}
		currentBlock = null;
	};

	const ensureThinkingBlock = () => {
		if (currentBlock?.type === "thinking") return;
		finishCurrentBlock();
		currentBlock = { type: "thinking", thinking: "" };
		blocks.push(currentBlock);
		stream.push({ type: "thinking_start", contentIndex: blockIndex(), partial: output });
	};

	const ensureTextBlock = () => {
		if (currentBlock?.type === "text") return;
		finishCurrentBlock();
		currentBlock = { type: "text", text: "" };
		blocks.push(currentBlock);
		stream.push({ type: "text_start", contentIndex: blockIndex(), partial: output });
	};

	const processToolCall = (toolCall: OllamaStreamToolCall, arrayIndex: number) => {
		const fn = toolCall.function;
		if (!fn) return;
		const index = fn.index ?? toolCall.index ?? arrayIndex;
		let state = toolStates.get(index);
		const name = fn.name ?? state?.name ?? "";
		const id = toolCall.id ?? state?.id ?? uuidv7();

		if (!state) {
			state = {
				type: "toolCall",
				id,
				name,
				arguments: {},
				contentIndex: blocks.length,
				started: false,
				partialArgs: "",
			};
			toolStates.set(index, state);
		}

		if (name && !state.name) state.name = name;
		if (toolCall.id) state.id = toolCall.id;

		let argsDelta = "";
		if (fn.arguments !== undefined) {
			if (typeof fn.arguments === "string") {
				state.partialArgs = `${state.partialArgs ?? ""}${fn.arguments}`;
				state.arguments = parseStreamingJson<Record<string, unknown>>(state.partialArgs);
				argsDelta = fn.arguments;
			} else if (typeof fn.arguments === "object" && fn.arguments !== null) {
				state.arguments = fn.arguments as Record<string, unknown>;
				argsDelta = JSON.stringify(fn.arguments);
			}
		}

		if (!state.started) {
			blocks[state.contentIndex] = state;
			stream.push({ type: "toolcall_start", contentIndex: state.contentIndex, partial: output });
			state.started = true;
		}

		if (argsDelta) {
			stream.push({
				type: "toolcall_delta",
				contentIndex: state.contentIndex,
				delta: argsDelta,
				partial: output,
			});
		}
	};

	const finalizeToolCalls = () => {
		for (const state of toolStates.values()) {
			if (!state.started) continue;
			if (state.partialArgs) {
				state.arguments = parseStreamingJson<Record<string, unknown>>(state.partialArgs);
				delete state.partialArgs;
			}
			const toolCall: ToolCall = {
				type: "toolCall",
				id: state.id,
				name: state.name,
				arguments: state.arguments,
			};
			blocks[state.contentIndex] = toolCall;
			stream.push({ type: "toolcall_end", contentIndex: state.contentIndex, toolCall, partial: output });
		}
	};

	for await (const record of records) {
		const message = record.message;
		if (message?.thinking) {
			ensureThinkingBlock();
			const block = blocks[blockIndex()] as ThinkingContent;
			block.thinking += message.thinking;
			stream.push({
				type: "thinking_delta",
				contentIndex: blockIndex(),
				delta: message.thinking,
				partial: output,
			});
		}
		if (message?.content) {
			ensureTextBlock();
			const block = blocks[blockIndex()] as TextContent;
			block.text += message.content;
			stream.push({
				type: "text_delta",
				contentIndex: blockIndex(),
				delta: message.content,
				partial: output,
			});
		}
		if (message?.tool_calls) {
			finishCurrentBlock();
			for (const [index, toolCall] of message.tool_calls.entries()) {
				processToolCall(toolCall, index);
			}
		}

		if (record.done) {
			sawDone = true;
			finishCurrentBlock();
			finalizeToolCalls();
			output.rawStopReason = record.done_reason;
			const hasToolCalls = output.content.some((block) => block.type === "toolCall");
			output.stopReason = record.done_reason === "length" ? "length" : hasToolCalls ? "toolUse" : "stop";
			const input = record.prompt_eval_count ?? 0;
			const outputTokens = record.eval_count ?? 0;
			output.usage = {
				input,
				output: outputTokens,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: input + outputTokens,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			};
			calculateCost(model, output.usage);
		}
	}

	if (!sawDone) {
		throw new Error("Ollama stream ended before done: true");
	}
}

async function requestOllamaStream(
	model: Model<"ollama">,
	payload: OllamaChatPayload,
	options?: OllamaOptions,
): Promise<AsyncIterable<OllamaStreamRecord>> {
	const url = new URL(`${model.baseUrl.replace(/\/+$/u, "")}/api/chat`);
	const headers = new Headers({
		"User-Agent": getPiUserAgent(),
		accept: "application/x-ndjson, application/json",
		"content-type": "application/json",
	});
	for (const source of [model.headers, options?.headers]) {
		if (!source) continue;
		for (const [name, value] of Object.entries(source)) {
			if (value === null) headers.delete(name);
			else headers.set(name, value);
		}
	}

	const fetchImpl = options?.fetch ?? globalThis.fetch;
	const response = await retryProviderRequest(
		async () => {
			const response = await fetchImpl(url, {
				method: "POST",
				headers,
				body: JSON.stringify(payload),
				signal: options?.signal,
			});
			if (!response.ok) {
				const body = await response.text();
				throw new OllamaHttpError(response, body);
			}
			return response;
		},
		{
			maxRetries: options?.maxRetries,
			maxRetryDelayMs: options?.maxRetryDelayMs,
			signal: options?.signal,
		},
	);

	await options?.onResponse?.({ status: response.status, headers: headersToRecord(response.headers) }, model);

	if (!response.body) {
		throw new Error("Ollama response has no body");
	}

	return readOllamaRecords(response.body, options?.signal);
}

export const stream: StreamFunction<"ollama", OllamaOptions> = (
	model: Model<"ollama">,
	context: Context,
	options?: OllamaOptions,
): AssistantMessageEventStream => {
	const eventStream = new AssistantMessageEventStream();

	void (async () => {
		const output: AssistantMessage = {
			role: "assistant",
			content: [],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "pending",
			timestamp: Date.now(),
		};

		try {
			const samplingParams =
				model.samplingParams || options?.samplingParams
					? { ...model.samplingParams, ...options?.samplingParams }
					: undefined;
			const resolvedOptions: OllamaOptions = { ...options, samplingParams };
			const transformedMessages = transformMessages(context.messages, model);
			let payload = buildChatPayload(model, context, transformedMessages, resolvedOptions);
			const nextPayload = await resolvedOptions.onPayload?.(payload, model);
			if (nextPayload !== undefined) payload = nextPayload as OllamaChatPayload;

			const records = await requestOllamaStream(model, payload, resolvedOptions);
			eventStream.push({ type: "start", partial: output });
			await consumeOllamaStream(model, output, eventStream, records);

			if (resolvedOptions.signal?.aborted) {
				throw createAbortError();
			}

			eventStream.push({
				type: "done",
				reason: output.stopReason as "stop" | "length" | "toolUse",
				message: output,
			});
			eventStream.end();
		} catch (error) {
			normalizeTerminalContent(output.content);
			const aborted = options?.signal?.aborted ?? (error instanceof Error && error.name === "AbortError");
			output.stopReason = aborted ? "aborted" : "error";
			if (error instanceof OllamaHttpError) {
				const body = error.body.trim();
				output.errorMessage = body ? `${error.status}: ${body}` : `${error.status}: ${error.message}`;
			} else if (error instanceof Error) {
				output.errorMessage = error.message;
			} else {
				output.errorMessage = String(error);
			}
			eventStream.push({ type: "error", reason: output.stopReason, error: output });
			eventStream.end();
		}
	})();

	return eventStream;
};

export const streamSimple: StreamFunction<"ollama", SimpleStreamOptions> = (
	model: Model<"ollama">,
	context: Context,
	options?: SimpleStreamOptions,
): AssistantMessageEventStream => {
	return stream(model, context, {
		...buildBaseOptions(model, context, options, options?.apiKey),
		think: !!(model.reasoning && options?.reasoning !== undefined),
		toolChoice: options?.toolChoice,
	});
};
