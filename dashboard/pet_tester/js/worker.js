// Code that runs one network in the background, so the page never freezes.
// Each network gets its own worker; the function below becomes the worker's whole program.

function networkWorker() {
  let session = null;

  const decode = texts => {
    const pieces = texts.map(atob);
    const bytes = new Uint8Array(pieces.reduce((n, p) => n + p.length, 0));
    let at = 0;
    for (const p of pieces) for (let i = 0; i < p.length; i++) bytes[at++] = p.charCodeAt(i);
    return bytes;
  };
  const link = texts => URL.createObjectURL(new Blob([decode(texts)], { type: "text/javascript" }));

  async function start({ runtime, model }) {
    importScripts(link(runtime.js));
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = { mjs: link(runtime.mjs) };
    ort.env.wasm.wasmBinary = decode(runtime.wasm);
    ort.env.logLevel = "error";
    session = await ort.InferenceSession.create(decode(model), { executionProviders: ["wasm"], logSeverityLevel: 3 });
  }

  async function run({ image }) {
    const begin = performance.now();
    const result = await session.run({ image: new ort.Tensor("uint8", image, [256, 256, 3]) });
    const outputs = {};
    for (const [name, tensor] of Object.entries(result)) outputs[name] = tensor.data;
    return { outputs, ms: performance.now() - begin };
  }

  self.onmessage = async ({ data }) => {
    try {
      const answer = data.type === "start" ? await start(data) : await run(data);
      self.postMessage({ id: data.id, answer });
    } catch (error) {
      self.postMessage({ id: data.id, error: String(error?.message ?? error) });
    }
  };
}

// One network: loads its files on first use, then answers run(image) calls.
class Network {
  constructor(name) {
    this.name = name;
    this.waiting = new Map();
    this.nextId = 0;
    this.ready = null;
  }

  send(message) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id });
    });
  }

  load() {
    this.ready ??= (async () => {
      const runtime = await loadRuntime();
      const model = await loadParts("models", this.name, PET_MODELS[this.name].parts);
      const code = new Blob([`(${networkWorker})()`], { type: "text/javascript" });
      this.worker = new Worker(URL.createObjectURL(code));
      this.worker.onmessage = ({ data }) => {
        const { resolve, reject } = this.waiting.get(data.id);
        this.waiting.delete(data.id);
        data.error ? reject(new Error(data.error)) : resolve(data.answer);
      };
      await this.send({ type: "start", runtime, model });
    })();
    this.ready.catch(() => { this.ready = null; });      // a failed download can be tried again
    return this.ready;
  }

  async run(image) {
    await this.load();
    return this.send({ type: "run", image });
  }
}
