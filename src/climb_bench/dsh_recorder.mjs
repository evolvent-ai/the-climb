// Observe committed DSH events. The headless --json stream bounds long strings
// and includes private thinking. Neither is suitable for a benchmark transcript.
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const name = "climb-dsh-recorder";

function text(blocks) {
  return blocks.filter(b => b.type === "text").map(b => b.text).join("");
}

function project({ type, data, surfaceOp }) {
  switch (type) {
    case "turn/start":
      return {};
    case "request/context":
      return { provider: data.provider, model: data.model };
    case "user/message":
      if (data.source?.kind === "user") return { text: text(data.content) };
      break;
    case "assistant/attempt":
      return { status: Number(data.error?.status) || null };
    case "assistant/message": {
      const blocks = data.message.content;
      const calls = blocks.filter(b => b.type === "tool-call")
        .map(({ id, name, arguments: args }) => ({ id, name, args }));
      const u = data.usage;
      return {
        text: text(blocks), calls,
        usage: u && {
          input: u.inputTokens, output: u.outputTokens,
          cached: u.cacheReadTokens, written: u.cacheWriteTokens,
        },
      };
    }
    case "tool/result":
      if (surfaceOp === "append") {
        const m = data.message;
        return { id: m.toolCallId, text: text(m.content), error: !!m.isError };
      }
      break;
    case "turn/end":
      return { reason: data.reason?.kind };
  }
}

export function apply(ctx) {
  const dir = process.env.CLIMB_DSH_LOGS;
  const sessionFile = join(dir, "dsh-session-id");
  const output = join(dir, "dsh-events.jsonl");
  const key = process.env.DSH_GATEWAY_API_KEY;
  let active;
  ctx.on("session/event", (session, event) => {
    const data = project(event);
    if (!data) return;
    if (!active) {
      active = session.id;
      if (!/^session-[a-zA-Z0-9-]+$/.test(active)) throw Error("Invalid DSH session");
      try {
        writeFileSync(sessionFile, active, { flag: "wx", mode: 0o600 });
      } catch (err) {
        if (err.code !== "EEXIST" || readFileSync(sessionFile, "utf8") !== active) throw err;
      }
    }
    if (active !== session.id) throw Error("Unexpected second DSH session");
    const line = JSON.stringify({ session: active, time: event.time, type: event.type, ...data });
    appendFileSync(output, (key ? line.replaceAll(key, "[redacted]") : line) + "\n", { mode: 0o600 });
  });
}
