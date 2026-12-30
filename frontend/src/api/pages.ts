let worker: Worker | undefined;
let sequence = 0;
const pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>();

function createWorker() {
  const instance = new Worker(new URL("./pages.worker.ts", import.meta.url));
  instance.onmessage = ({ data: { id, result, error } }) => {
    const call = pending.get(id);
    pending.delete(id);
    if (error) call?.reject(new Error(error));
    else call?.resolve(result);
  };
  instance.onerror = () => {
    for (const call of pending.values()) call.reject(new Error("ブラウザ内のゲームを起動できませんでした。"));
    pending.clear();
    instance.terminate();
    worker = undefined;
  };
  return instance;
}

export function request(path: string, body: string) {
  const id = ++sequence;
  const indexURL = new URL("runtime/", document.baseURI).href;
  const instance = (worker ??= createWorker());
  return new Promise<unknown>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    instance.postMessage({ id, path, body, indexURL });
  });
}
