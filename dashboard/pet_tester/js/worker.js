// Code that runs the networks in the background, so the page never freezes.
// The function below becomes the worker's whole program.

function networkWorker() {
  const sessions = {};
  let options = null;

  async function start({ runtime, device }) {
    const link = bytes => URL.createObjectURL(new Blob([bytes], { type: "text/javascript" }));
    importScripts(link(runtime.js));
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = { mjs: link(runtime.mjs) };
    ort.env.wasm.wasmBinary = runtime.wasm;
    ort.env.logLevel = "error";
    if (device === "gpu") ort.env.webgpu.powerPreference = "high-performance";
    options = { executionProviders: [device === "gpu" ? "webgpu" : "wasm"], logSeverityLevel: 3 };
  }

  async function open({ name, model }) {
    sessions[name] = await ort.InferenceSession.create(new Uint8Array(model), options);
  }

  async function run({ name, image }) {
    const begin = performance.now();
    const result = await sessions[name].run({ image: new ort.Tensor("uint8", image, [256, 256, 3]) });
    const outputs = {};
    for (const [key, tensor] of Object.entries(result)) outputs[key] = tensor.data;
    return { outputs, ms: performance.now() - begin };
  }

  // One job at a time: the graphics card runtime cannot run two networks at once.
  const jobs = { start, open, run };
  let last = Promise.resolve();
  self.onmessage = ({ data }) => {
    last = last.then(async () => {
      try {
        self.postMessage({ id: data.id, answer: await jobs[data.type](data) });
      } catch (error) {
        self.postMessage({ id: data.id, error: String(error?.message ?? error) });
      }
    });
  };
}

// A background worker with the ONNX runtime for one device.
class Engine {
  constructor(device) {
    this.waiting = new Map();
    this.nextId = 0;
    const code = new Blob([`(${networkWorker})()`], { type: "text/javascript" });
    this.worker = new Worker(URL.createObjectURL(code));
    this.worker.onmessage = ({ data }) => {
      const { resolve, reject } = this.waiting.get(data.id);
      this.waiting.delete(data.id);
      data.error ? reject(new Error(data.error)) : resolve(data.answer);
    };
    this.started = loadRuntime(device).then(runtime => this.send({ type: "start", runtime, device }));
  }

  send(message) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id });
    });
  }
}

let gpuEngine = null;

// One network: loads its files on first use, then answers run(image) calls.
// On the graphics card all networks share one worker; on the processor each has its own,
// so they run side by side. If the graphics card fails, the network moves to the processor.
class Network {
  constructor(name) {
    this.name = name;
    this.device = null;
    this.ready = null;
  }

  async open(device) {
    const engine = device === "gpu" ? gpuEngine ??= new Engine("gpu") : new Engine("cpu");
    await engine.started;
    const model = await loadFile("models", this.name, PET_MODELS[this.name].parts);
    await engine.send({ type: "open", name: this.name, model });
    this.engine = engine;
    this.device = device;
  }

  load() {
    this.ready ??= (async () => {
      const device = await (Network.device ??= chooseDevice());
      try {
        await this.open(device);
      } catch (error) {
        if (device === "cpu") throw error;
        console.warn(`${this.name}: graphics card failed, using the processor.`, error);
        await this.open("cpu");
      }
    })();
    this.ready.catch(() => { this.ready = null; });      // a failed load can be tried again
    return this.ready;
  }

  async run(image) {
    await this.load();
    const job = { type: "run", name: this.name, image };
    try {
      return await this.engine.send(job);
    } catch (error) {
      if (this.device === "cpu") throw error;
      console.warn(`${this.name}: graphics card failed, using the processor.`, error);
      this.ready = this.open("cpu");
      await this.ready;
      return this.engine.send(job);
    }
  }
}
