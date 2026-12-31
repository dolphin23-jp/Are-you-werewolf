// Classic worker so the Pyodide loader and its WASM glue run off the UI thread.
declare function importScripts(url: string): void;
declare const loadPyodide: typeof import("pyodide").loadPyodide;

async function initialize(indexURL: string) {
  importScripts(indexURL + "pyodide.js");
  const [python, response] = await Promise.all([
    loadPyodide({ indexURL }),
    fetch(indexURL + "game.json", { cache: "no-cache" }),
  ]);
  if (!response.ok) throw new Error("ゲームデータの読み込みに失敗しました");
  const sources: Record<string, string> = await response.json();
  for (const [file, source] of Object.entries(sources)) {
    python.FS.mkdirTree(file.slice(0, file.lastIndexOf("/")));
    python.FS.writeFile(file, source);
  }
  return python.runPython("from app.pages.session import request_json\nrequest_json") as
    (path: string, body: string) => string;
}

let engine: ReturnType<typeof initialize> | undefined;
self.onmessage = async ({ data: { id, path, body, indexURL } }) => {
  try {
    const handle = await (engine ??= initialize(indexURL));
    // Pass user text as data; never interpolate it into Python code.
    self.postMessage({ id, result: JSON.parse(handle(path, body)) });
  } catch (e) {
    if (path === "/api/games") engine = undefined;
    const message = e instanceof Error ? e.message : String(e);
    console.error(message);
    const reason = message.match(/(?:ValueError|GameError): (.+)/)?.[1];
    self.postMessage({ id, error: reason ?? "ゲームを読み込めませんでした。ページを再読み込みしてください。" });
  }
};
