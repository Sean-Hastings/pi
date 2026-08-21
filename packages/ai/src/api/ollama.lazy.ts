import type { ProviderStreams } from "../types.ts";
import { lazyApi } from "./lazy.ts";

export const ollamaApi = (): ProviderStreams => lazyApi(() => import("./ollama.ts"));
