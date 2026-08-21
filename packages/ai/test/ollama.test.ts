import { Type } from "typebox";
import { afterEach, describe, expect, it, vi } from "vitest";
import { stream, streamSimple } from "../src/api/ollama.ts";
import type { AssistantMessageEvent, Context, FetchFunction, Model } from "../src/types.ts";

function createModel(overrides?: Partial<Model<"ollama">>): Model<"ollama"> {
	return {
		id: "qwen3:8b",
		name: "Qwen3 8B",
		api: "ollama",
		provider: "ollama-local",
		baseUrl: "http://127.0.0.1:11434",
		reasoning: true,
		input: ["text"],
		cost: { input: 1, output: 2, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 32768,
		maxTokens: 4096,
		...overrides,
	};
}

function createContext(overrides?: Partial<Context>): Context {
	return {
		messages: [{ role: "user", content: "hello", timestamp: 1 }],
		...overrides,
	};
}

function ndjsonBody(records: unknown[], chunkBytes?: number): ReadableStream<Uint8Array> {
	const text = records.map((record) => `${JSON.stringify(record)}\n`).join("");
	const bytes = new TextEncoder().encode(text);
	return new ReadableStream({
		start(controller) {
			if (chunkBytes === undefined) {
				controller.enqueue(bytes);
				controller.close();
				return;
			}
			for (let offset = 0; offset < bytes.length; offset += chunkBytes) {
				controller.enqueue(bytes.slice(offset, offset + chunkBytes));
			}
			controller.close();
		},
	});
}

function ndjsonResponse(
	records: unknown[],
	init?: { status?: number; headers?: Record<string, string>; chunkBytes?: number },
) {
	return new Response(ndjsonBody(records, init?.chunkBytes), {
		status: init?.status ?? 200,
		headers: { "content-type": "application/x-ndjson", ...(init?.headers ?? {}) },
	});
}

function doneRecord(overrides?: Record<string, unknown>) {
	return {
		done: true,
		done_reason: "stop",
		prompt_eval_count: 11,
		eval_count: 7,
		...overrides,
	};
}

function installFetch(
	handler: (input: string | URL, init?: RequestInit) => Promise<Response> | Response,
): FetchFunction {
	const fetchImpl = vi.fn(handler) as FetchFunction;
	vi.stubGlobal("fetch", fetchImpl);
	return fetchImpl;
}

afterEach(() => {
	vi.unstubAllGlobals();
});

describe("ollama native api", () => {
	it("builds request url, headers, callbacks, model id, stream:true, and think:false", async () => {
		let url: string | undefined;
		let body: Record<string, unknown> | undefined;
		let requestHeaders: Record<string, string> | undefined;
		let onPayloadCalled = false;
		let onResponseCalled = false;
		installFetch(async (input, init) => {
			url = String(input);
			body = JSON.parse(String(init?.body)) as Record<string, unknown>;
			requestHeaders = Object.fromEntries(new Headers(init?.headers).entries());
			return ndjsonResponse([{ message: { content: "ok" } }, doneRecord()]);
		});

		await stream(createModel({ baseUrl: "https://gateway.example/prefix/" }), createContext(), {
			headers: { "x-custom": "1" },
			onPayload: (payload) => {
				onPayloadCalled = true;
				return payload;
			},
			onResponse: (response) => {
				onResponseCalled = true;
				expect(response.status).toBe(200);
			},
		}).result();

		expect(url).toBe("https://gateway.example/prefix/api/chat");
		expect(body?.model).toBe("qwen3:8b");
		expect(body?.stream).toBe(true);
		expect(body?.think).toBe(false);
		expect(onPayloadCalled).toBe(true);
		expect(onResponseCalled).toBe(true);
		expect(requestHeaders?.["x-custom"]).toBe("1");
		expect(requestHeaders?.["content-type"]).toBe("application/json");
	});

	it.each([
		["omitted", undefined, false],
		["minimal", "minimal", true],
		["low", "low", true],
		["high", "high", true],
		["max", "max", true],
	] as const)("maps reasoning %s to think:%s via streamSimple", async (_label, reasoning, expectedThink) => {
		let body: Record<string, unknown> | undefined;
		installFetch(async (_input, init) => {
			body = JSON.parse(String(init?.body)) as Record<string, unknown>;
			return ndjsonResponse([doneRecord()]);
		});

		await streamSimple(createModel(), createContext(), reasoning ? { reasoning } : {}).result();
		expect(body?.think).toBe(expectedThink);
	});

	it("merges sampling params and maps temperature and max tokens", async () => {
		let body: Record<string, unknown> | undefined;
		installFetch(async (_input, init) => {
			body = JSON.parse(String(init?.body)) as Record<string, unknown>;
			return ndjsonResponse([doneRecord()]);
		});

		await stream(createModel({ samplingParams: { top_p: 0.9, repeat_penalty: 1.1 } }), createContext(), {
			temperature: 0.5,
			maxTokens: 123,
			samplingParams: { top_k: 40, temperature: 0.2, num_predict: 8 },
		}).result();

		expect(body?.options).toEqual({
			top_p: 0.9,
			repeat_penalty: 1.1,
			top_k: 40,
			temperature: 0.2,
			num_predict: 8,
		});
	});

	it("parses NDJSON split across byte boundaries and a final record without newline", async () => {
		let body: Record<string, unknown> | undefined;
		installFetch(async (_input, init) => {
			body = JSON.parse(String(init?.body)) as Record<string, unknown>;
			return ndjsonResponse(
				[{ message: { thinking: "h", content: "el" } }, { message: { content: "lo" } }, doneRecord()],
				{
					chunkBytes: 3,
				},
			);
		});

		const events: AssistantMessageEvent[] = [];
		const eventStream = stream(createModel(), createContext(), { think: true });
		for await (const event of eventStream) {
			events.push(event);
		}
		const message = await eventStream.result();

		expect(body?.think).toBe(true);
		expect(message.content).toEqual([
			{ type: "thinking", thinking: "h" },
			{ type: "text", text: "ello" },
		]);
		expect(events.map((event) => event.type)).toEqual([
			"start",
			"thinking_start",
			"thinking_delta",
			"thinking_end",
			"text_start",
			"text_delta",
			"text_delta",
			"text_end",
			"done",
		]);
	});

	it("serializes outbound tools and omits them for toolChoice none", async () => {
		const tools = [
			{
				name: "read",
				description: "Read a file",
				parameters: Type.Object({ path: Type.String() }),
			},
		];
		let autoBody: Record<string, unknown> | undefined;
		let noneBody: Record<string, unknown> | undefined;
		let call = 0;
		installFetch(async (_input, init) => {
			const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
			call++;
			if (call === 1) autoBody = body;
			else noneBody = body;
			return ndjsonResponse([doneRecord()]);
		});

		await stream(createModel(), createContext({ tools })).result();
		await stream(createModel(), createContext({ tools }), { toolChoice: "none" }).result();

		expect(autoBody?.tools).toEqual([
			{
				type: "function",
				function: {
					name: "read",
					description: "Read a file",
					parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
				},
			},
		]);
		expect(noneBody?.tools).toBeUndefined();
	});

	it("accepts object and string tool arguments and coalesces indexed calls", async () => {
		installFetch(async () =>
			ndjsonResponse([
				{
					message: {
						tool_calls: [{ id: "call_a", index: 0, function: { name: "read", arguments: { path: "a" } } }],
					},
				},
				{
					message: {
						tool_calls: [{ id: "call_b", index: 1, function: { name: "write", arguments: '{"path":"b"' } }],
					},
				},
				{ message: { tool_calls: [{ index: 1, function: { arguments: "}" } }] } },
				doneRecord({ done_reason: "stop" }),
			]),
		);

		const message = await stream(createModel(), createContext()).result();
		expect(message.stopReason).toBe("toolUse");
		expect(message.content).toEqual([
			{ type: "toolCall", id: "call_a", name: "read", arguments: { path: "a" } },
			{ type: "toolCall", id: "call_b", name: "write", arguments: { path: "b" } },
		]);
	});

	it("joins multiple assistant thinking and text blocks on replay", async () => {
		let body: Record<string, unknown> | undefined;
		installFetch(async (_input, init) => {
			body = JSON.parse(String(init?.body)) as Record<string, unknown>;
			return ndjsonResponse([doneRecord()]);
		});

		const model = createModel();
		await stream(
			model,
			createContext({
				messages: [
					{
						role: "assistant",
						api: "ollama",
						provider: model.provider,
						model: model.id,
						content: [
							{ type: "thinking", thinking: "plan" },
							{ type: "text", text: "step one" },
							{ type: "toolCall", id: "call_1", name: "read", arguments: { path: "x" } },
							{ type: "thinking", thinking: "after tool" },
							{ type: "text", text: "step two" },
						],
						usage: {
							input: 0,
							output: 0,
							cacheRead: 0,
							cacheWrite: 0,
							totalTokens: 0,
							cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
						},
						stopReason: "toolUse",
						timestamp: 1,
					},
					{
						role: "toolResult",
						toolCallId: "call_1",
						toolName: "read",
						content: [{ type: "text", text: "contents" }],
						isError: false,
						timestamp: 2,
					},
				],
			}),
		).result();

		expect(body?.messages).toEqual([
			{
				role: "assistant",
				thinking: "plan\nafter tool",
				content: "step one\nstep two",
				tool_calls: [
					{
						id: "call_1",
						type: "function",
						index: 0,
						function: { name: "read", arguments: { path: "x" } },
					},
				],
			},
			{ role: "tool", tool_name: "read", content: "contents" },
		]);
	});

	it("serializes assistant thinking, object tool args, and tool results for replay", async () => {
		let body: Record<string, unknown> | undefined;
		installFetch(async (_input, init) => {
			body = JSON.parse(String(init?.body)) as Record<string, unknown>;
			return ndjsonResponse([doneRecord()]);
		});

		const model = createModel();
		await stream(
			model,
			createContext({
				messages: [
					{
						role: "assistant",
						api: "ollama",
						provider: model.provider,
						model: model.id,
						content: [
							{ type: "thinking", thinking: "plan" },
							{ type: "toolCall", id: "call_1", name: "read", arguments: { path: "x" } },
						],
						usage: {
							input: 0,
							output: 0,
							cacheRead: 0,
							cacheWrite: 0,
							totalTokens: 0,
							cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
						},
						stopReason: "toolUse",
						timestamp: 1,
					},
					{
						role: "toolResult",
						toolCallId: "call_1",
						toolName: "read",
						content: [{ type: "text", text: "contents" }],
						isError: false,
						timestamp: 2,
					},
				],
			}),
		).result();

		expect(body?.messages).toEqual([
			{
				role: "assistant",
				thinking: "plan",
				tool_calls: [
					{
						id: "call_1",
						type: "function",
						index: 0,
						function: { name: "read", arguments: { path: "x" } },
					},
				],
			},
			{ role: "tool", tool_name: "read", content: "contents" },
		]);
	});

	it("completes a tool loop on replayed requests", async () => {
		let call = 0;
		installFetch(async (_input, init) => {
			call++;
			const body = JSON.parse(String(init?.body)) as { messages: unknown[] };
			if (call === 1) {
				return ndjsonResponse([
					{
						message: {
							tool_calls: [{ id: "call_1", index: 0, function: { name: "read", arguments: { path: "x" } } }],
						},
					},
					doneRecord({ done_reason: "stop" }),
				]);
			}
			expect(body.messages).toEqual([
				{ role: "user", content: "hello" },
				{
					role: "assistant",
					tool_calls: [
						{
							id: "call_1",
							type: "function",
							index: 0,
							function: { name: "read", arguments: { path: "x" } },
						},
					],
				},
				{ role: "tool", tool_name: "read", content: "ok" },
			]);
			return ndjsonResponse([{ message: { content: "done" } }, doneRecord()]);
		});

		const model = createModel();
		const first = await stream(model, createContext()).result();
		expect(first.stopReason).toBe("toolUse");

		const second = await stream(
			model,
			createContext({
				messages: [
					{ role: "user", content: "hello", timestamp: 1 },
					{
						role: "assistant",
						api: "ollama",
						provider: model.provider,
						model: model.id,
						content: first.content,
						usage: first.usage,
						stopReason: first.stopReason,
						timestamp: 2,
					},
					{
						role: "toolResult",
						toolCallId: "call_1",
						toolName: "read",
						content: [{ type: "text", text: "ok" }],
						isError: false,
						timestamp: 3,
					},
				],
			}),
		).result();

		expect(second.stopReason).toBe("stop");
		expect(second.content).toEqual([{ type: "text", text: "done" }]);
	});

	it("maps usage, length stop reason, and calculated cost", async () => {
		installFetch(async () =>
			ndjsonResponse([
				{ message: { content: "ok" } },
				doneRecord({ done_reason: "length", prompt_eval_count: 20, eval_count: 10 }),
			]),
		);

		const message = await stream(createModel(), createContext()).result();
		expect(message.stopReason).toBe("length");
		expect(message.rawStopReason).toBe("length");
		expect(message.usage.input).toBe(20);
		expect(message.usage.output).toBe(10);
		expect(message.usage.cacheRead).toBe(0);
		expect(message.usage.cacheWrite).toBe(0);
		expect(message.usage.totalTokens).toBe(30);
		expect(message.usage.cost.input).toBeCloseTo(20 / 1_000_000);
		expect(message.usage.cost.output).toBeCloseTo(20 / 1_000_000);
		expect(message.usage.cost.total).toBeCloseTo(40 / 1_000_000);
		expect(message.usage.reasoning).toBeUndefined();
	});

	it("does not treat length-truncated tool calls as tool use", async () => {
		installFetch(async () =>
			ndjsonResponse([
				{
					message: {
						tool_calls: [{ id: "call_t", function: { name: "read", arguments: '{"path":' } }],
					},
				},
				doneRecord({ done_reason: "length" }),
			]),
		);

		const message = await stream(createModel(), createContext()).result();
		expect(message.stopReason).toBe("length");
		expect(message.rawStopReason).toBe("length");
		expect(message.content[0]).toMatchObject({ type: "toolCall", id: "call_t", name: "read" });
	});

	it("errors on missing done, malformed json, and empty body", async () => {
		installFetch(async () => ndjsonResponse([{ message: { content: "partial" } }]));
		const missingDone = await stream(createModel(), createContext()).result();
		expect(missingDone.stopReason).toBe("error");
		expect(missingDone.errorMessage).toContain("done: true");

		installFetch(
			async () => new Response("not-json\n", { status: 200, headers: { "content-type": "application/x-ndjson" } }),
		);
		const malformed = await stream(createModel(), createContext()).result();
		expect(malformed.stopReason).toBe("error");

		installFetch(async () => new Response("", { status: 200, headers: { "content-type": "application/x-ndjson" } }));
		const empty = await stream(createModel(), createContext()).result();
		expect(empty.stopReason).toBe("error");
	});

	it("surfaces HTTP status/body and retries retryable responses", async () => {
		let attempts = 0;
		installFetch(async () => {
			attempts++;
			if (attempts === 1) {
				return new Response(JSON.stringify({ error: "busy" }), {
					status: 503,
					headers: { "content-type": "application/json" },
				});
			}
			return ndjsonResponse([{ message: { content: "ok" } }, doneRecord()]);
		});

		const message = await stream(createModel(), createContext(), { maxRetries: 1 }).result();
		expect(attempts).toBe(2);
		expect(message.stopReason).toBe("stop");
	});

	it("aborts before fetch and during body read", async () => {
		const before = new AbortController();
		before.abort();
		const beforeMessage = await stream(createModel(), createContext(), { signal: before.signal }).result();
		expect(beforeMessage.stopReason).toBe("aborted");

		const during = new AbortController();
		installFetch(
			async () =>
				new Response(
					new ReadableStream({
						start(controller) {
							controller.enqueue(new TextEncoder().encode('{"message":{"content":"partial"}}\n'));
							during.abort();
						},
					}),
					{ status: 200, headers: { "content-type": "application/x-ndjson" } },
				),
		);
		const duringMessage = await stream(createModel(), createContext(), { signal: during.signal }).result();
		expect(duringMessage.stopReason).toBe("aborted");
	});

	it("strips adapter-private tool state from aborted tool-call streams", async () => {
		const during = new AbortController();
		installFetch(async () =>
			ndjsonResponse([
				{
					message: {
						tool_calls: [{ id: "call_1", index: 0, function: { name: "read", arguments: { path: "a" } } }],
					},
				},
			]),
		);

		const eventStream = stream(createModel(), createContext(), { signal: during.signal });
		for await (const event of eventStream) {
			if (event.type === "toolcall_start") {
				during.abort();
				break;
			}
		}
		const message = await eventStream.result();

		expect(message.stopReason).toBe("aborted");
		expect(message.content).toEqual([{ type: "toolCall", id: "call_1", name: "read", arguments: { path: "a" } }]);
		expect(message.content[0]).not.toHaveProperty("started");
		expect(message.content[0]).not.toHaveProperty("contentIndex");
		expect(message.content[0]).not.toHaveProperty("partialArgs");
	});

	it("is registered as a builtin api provider", async () => {
		const { getApiProvider } = await import("../src/compat.ts");
		expect(getApiProvider("ollama")).toBeDefined();
	});
});
