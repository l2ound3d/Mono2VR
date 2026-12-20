/* Thin Tauri 2 helpers. The webview injects __TAURI_INTERNALS__; no Node bundle. */

function tauriReady() {
  return typeof window.__TAURI_INTERNALS__ !== "undefined";
}

function invoke(command, args) {
  if (!tauriReady()) {
    return Promise.reject(new Error("The desktop bridge is not available."));
  }
  return window.__TAURI_INTERNALS__.invoke(command, args || {}).catch((err) => {
    throw err instanceof Error ? err : new Error(String(err));
  });
}

function listen(event, handler) {
  if (!tauriReady()) {
    return Promise.resolve(() => {});
  }
  const internals = window.__TAURI_INTERNALS__;
  return internals
    .invoke("plugin:event|listen", {
      event,
      target: { kind: "Any" },
      handler: internals.transformCallback(handler),
    })
    .then((id) => () => internals.invoke("plugin:event|unlisten", { event, eventId: id }));
}

function windowCommand(command) {
  return invoke("plugin:window|" + command, { label: "main" });
}
