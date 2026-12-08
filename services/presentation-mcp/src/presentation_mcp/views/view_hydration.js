// The view's hydration layer, inlined into the renderer page ahead of every
// script Prefab ships (`presentation_mcp.theme.renderer_html`).
//
// Prefab's bridge validates each `ui/notifications/tool-result` against the
// MCP SDK's `CallToolResultSchema` and drops a message that fails it, with no
// error and no retry. This listener is registered first, so it sees every
// message from the host before Prefab does and edits `event.data` in place.
//
// A result can also arrive with no shell to draw: claude.ai drops
// `structuredContent` and `_meta` from some results
// (anthropics/claude-ai-mcp#1158). The script then reads the component again
// through the host, pinned by `_meta`, `structuredContent`, the lead's text or
// the call's arguments, and hands Prefab that result in place of the broken
// one, or, where it cannot, a notice.
//
// `theme.py` replaces the config placeholder below with a JSON object:
//   viewStateKey      the `_meta` key whose object merges into the view's state
//   viewShellKey      the `_meta` key a result carries its shell under
//   componentKey      the `_meta` key naming a result's `{component_id, revision}`
//   reread            the call that reads a stored component, on the surface the
//                     page was read from: `tool`, `id` (the argument taking the
//                     component id), and `extra` (the arguments sent beside it)
//   rereadDeadlineMs  how long a re-read may take before the notice is drawn
//   notice            the Prefab shell drawn when the view has nothing to draw
(() => {
  "use strict";

  const DFO = __DFO_CONFIG__;
  const TOOL_INPUT = "ui/notifications/tool-input";
  const TOOL_RESULT = "ui/notifications/tool-result";
  const TOOL_CANCELLED = "ui/notifications/tool-cancelled";

  const isObject = (value) =>
    value !== null && typeof value === "object" && !Array.isArray(value);

  // Hosts write `null` into optional result fields (claude.ai sends
  // `annotations: null` on content blocks, anthropics/claude-ai-mcp#647), and
  // the schema accepts an absent member there and rejects a null one. Every
  // null-valued key goes, at any depth, except below `structuredContent` and
  // below any `_meta` key, where nulls are data. Null array items go too.
  // No `CallToolResult` member or array outside those subtrees accepts null,
  // so this removes no real value.
  const dropNulls = (node, atTop) => {
    if (Array.isArray(node)) {
      for (let index = node.length - 1; index >= 0; index--) {
        if (node[index] === null) node.splice(index, 1);
        else dropNulls(node[index], false);
      }
      return;
    }
    if (!isObject(node)) return;
    for (const key of Object.keys(node)) {
      const value = node[key];
      if (value === null) delete node[key];
      else if (key !== "_meta" && !(atTop && key === "structuredContent")) {
        dropNulls(value, false);
      }
    }
  };

  // Prefab builds a view's state from `structuredContent.state` alone. DFO
  // sends the data in `_meta[viewStateKey]`, which a host keeps from the
  // model, so it merges into that state here. A host that keeps `_meta` from
  // the view leaves the state as the shell wrote it.
  const mergeViewState = (params) => {
    const content = params.structuredContent;
    const incoming = isObject(params._meta)
      ? params._meta[DFO.viewStateKey]
      : undefined;
    if (!isObject(content) || !isObject(incoming)) return;
    if (!isObject(content.state)) content.state = {};
    Object.assign(content.state, incoming);
  };

  const hasView = (params) =>
    isObject(params.structuredContent) &&
    isObject(params.structuredContent.view);

  // DFO sends a result's shell in `_meta[viewShellKey]` and leaves
  // `structuredContent` empty, since a client that does not draw views sends
  // `structuredContent` to its model in place of the text. Prefab draws from
  // `structuredContent`, so the shell moves there.
  const liftViewShell = (params) => {
    const shell = isObject(params._meta)
      ? params._meta[DFO.viewShellKey]
      : undefined;
    if (!hasView(params) && isObject(shell)) params.structuredContent = shell;
  };

  // Everything a tool result needs before Prefab parses it.
  const prepareResult = (params) => {
    dropNulls(params, true);
    liftViewShell(params);
    mergeViewState(params);
  };

  // Tool results the script hands Prefab itself. Its own listener passes
  // them through untouched.
  const dispatched = new WeakSet();

  const deliver = (params) => {
    const data = { jsonrpc: "2.0", method: TOOL_RESULT, params };
    dispatched.add(data);
    window.dispatchEvent(
      new MessageEvent("message", { data, source: window.parent }),
    );
  };

  const deliverNotice = () =>
    deliver({ content: [], structuredContent: structuredClone(DFO.notice) });

  // The `component_id` and `revision` a write_component or describe_component
  // result names in `_meta[componentKey]`.
  const pinFromMeta = (meta) => {
    const pin = isObject(meta) ? meta[DFO.componentKey] : undefined;
    if (
      isObject(pin) &&
      typeof pin.component_id === "string" &&
      Number.isInteger(pin.revision)
    ) {
      return { component_id: pin.component_id, revision: pin.revision };
    }
    return null;
  };

  // The `component_id` and `revision` a result's `structuredContent` names at
  // its top level.
  const pinFromStructured = (structured) => {
    if (
      isObject(structured) &&
      typeof structured.component_id === "string" &&
      Number.isInteger(structured.revision)
    ) {
      return {
        component_id: structured.component_id,
        revision: structured.revision,
      };
    }
    return null;
  };

  // A fallback for a host bug: claude.ai drops both `structuredContent` and
  // `_meta` from a result it replays after a conversation reload
  // (anthropics/claude-ai-mcp#1158), leaving only the text. The chart's lead
  // names its revision as `cmp_1`, revision 3 in backticks, written by
  // `common.mcp.component_pin.component_pin` alone, and the first such pin in
  // the text is read here. Delete this fallback once claude.ai replays full
  // results.
  const TEXT_PIN = /`([^`\s]+)`, revision (\d+)/;

  const pinFromText = (content) => {
    if (!Array.isArray(content)) return null;
    for (const block of content) {
      if (!isObject(block) || block.type !== "text") continue;
      if (typeof block.text !== "string") continue;
      const match = TEXT_PIN.exec(block.text);
      if (match !== null) {
        return { component_id: match[1], revision: Number(match[2]) };
      }
    }
    return null;
  };

  // The arguments of the last `tool-input`. Only describe_component's pin a
  // component. write_component's always carry an `intent`, and a revise's
  // `component_id` names the component before the write, which may have
  // been refused.
  let toolArguments = null;

  const pinFromArguments = () => {
    if (!isObject(toolArguments) || "intent" in toolArguments) return null;
    // Without a revision the re-read would draw the component as it stands
    // now, which a later revise may have changed since this result.
    if (typeof toolArguments.component_id !== "string") return null;
    if (!Number.isInteger(toolArguments.revision)) return null;
    return {
      component_id: toolArguments.component_id,
      revision: toolArguments.revision,
    };
  };

  // Counts the tool results and cancellations the host has sent. A re-read
  // belongs to the one current when it started, and its reply or deadline
  // is dropped once a later one arrives, so it cannot draw over that.
  let generation = 0;

  // A re-read's deadline timer and generation, by request id.
  const pending = new Map();
  const REQUEST_PREFIX = "dfo-hydrate-";
  let requests = 0;

  // The request runs whether or not the host's `ui/initialize` reply
  // advertises `serverTools`. claude.ai web forwards a view's `tools/call`
  // for the component's read and returns the full result, while whether it
  // advertises the capability is unobserved, so a gate could drop the one
  // host this exists for. A host that cannot proxy the call may never reply,
  // and the deadline turns that silence into the notice. It sits above the
  // 45 s at which the public server's `_CallLimit` (`harness.public_parent`)
  // stops any call from an outside client, so a reply comes before it or
  // not at all.
  const reread = (pin) => {
    const id = `${REQUEST_PREFIX}${++requests}`;
    const startedAt = generation;
    const timer = setTimeout(() => {
      pending.delete(id);
      if (startedAt === generation) deliverNotice();
    }, DFO.rereadDeadlineMs);
    pending.set(id, { timer, generation: startedAt });
    const args = {
      [DFO.reread.id]: pin.component_id,
      revision: pin.revision,
      ...DFO.reread.extra,
    };
    window.parent.postMessage(
      {
        jsonrpc: "2.0",
        id,
        method: "tools/call",
        params: { name: DFO.reread.tool, arguments: args },
      },
      "*",
    );
  };

  // A reply to `reread`. A reply after the deadline finds no timer and is
  // dropped, since the notice is already drawn. So is a reply to a re-read
  // that a later tool result or cancellation overtook.
  const onRereadReply = (message) => {
    const entry = pending.get(message.id);
    if (entry === undefined) return;
    clearTimeout(entry.timer);
    pending.delete(message.id);
    if (entry.generation !== generation) return;
    const result = message.result;
    // A host that writes null into absent fields may send `error: null`
    // beside a good result.
    if (message.error != null || !isObject(result) || result.isError === true) {
      deliverNotice();
      return;
    }
    prepareResult(result);
    if (hasView(result)) deliver(result);
    else deliverNotice();
  };

  // A tool result with no shell to draw. Prefab would drop it, so it stops
  // here and something drawable goes in its place. An error result is not
  // re-read, since a refused revise names a component the write left unchanged.
  const replaceBrokenResult = (params) => {
    const pin =
      params.isError === true
        ? null
        : (pinFromMeta(params._meta) ??
          pinFromStructured(params.structuredContent) ??
          pinFromText(params.content) ??
          pinFromArguments());
    if (pin === null) deliverNotice();
    else reread(pin);
  };

  // Like Prefab's own bridge transport, it ignores a message whose source is
  // not the host window.
  const onHostMessage = (event) => {
    if (event.source !== window.parent) return;
    const message = event.data;
    if (!isObject(message) || dispatched.has(message)) return;
    if (
      typeof message.id === "string" &&
      message.id.startsWith(REQUEST_PREFIX)
    ) {
      // The script's own request. Prefab's bridge has no such id pending.
      event.stopImmediatePropagation();
      onRereadReply(message);
      return;
    }
    // Prefab has no handler for a cancellation and would keep its
    // placeholder up for good.
    if (message.method === TOOL_CANCELLED) {
      generation++;
      deliverNotice();
      return;
    }
    if (!isObject(message.params)) return;
    if (message.method === TOOL_INPUT) {
      toolArguments = message.params.arguments;
      return;
    }
    if (message.method !== TOOL_RESULT) return;
    generation++;
    prepareResult(message.params);
    if (hasView(message.params)) return;
    event.stopImmediatePropagation();
    replaceBrokenResult(message.params);
  };

  window.addEventListener("message", onHostMessage);
})();
