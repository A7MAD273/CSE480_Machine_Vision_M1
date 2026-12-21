// Loads the networks and the ONNX runtime.
// Every big file is base64 text inside a .js file that calls petPart(name, index, text).
// This way the page also works when index.html is opened with a double click.

const petParts = {};

function petPart(name, index, text) {
  petParts[`${name}.${index}`] = text;
}

function addScript(src) {
  return new Promise((resolve, reject) => {
    const tag = document.createElement("script");
    tag.src = src;
    tag.onload = () => { tag.remove(); resolve(); };
    tag.onerror = () => { tag.remove(); reject(new Error(`Could not load ${src}`)); };
    document.head.append(tag);
  });
}

// Returns the bytes of one file. The browser decodes the base64 itself (a data: address),
// which stays fast even in browsers that run JavaScript slowly for security.
async function loadFile(folder, name, count) {
  const parts = await Promise.all(Array.from({ length: count }, async (_, i) => {
    await addScript(`${folder}/${name}.${i}.js`);
    const text = petParts[`${name}.${i}`];
    delete petParts[`${name}.${i}`];
    return (await fetch(`data:application/octet-stream;base64,${text}`)).blob();
  }));
  return new Blob(parts).arrayBuffer();
}

// "gpu" when the browser can use a real graphics card (WebGPU), otherwise "cpu".
// Adding ?device=cpu or ?device=gpu to the address forces one of them.
async function chooseDevice() {
  const forced = new URLSearchParams(location.search).get("device");
  if (forced) return forced;
  try {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    return adapter && !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter) ? "gpu" : "cpu";
  } catch {
    return "cpu";
  }
}

const runtimes = {};

// The ONNX runtime for one device: its script, its helper module and its WebAssembly file.
function loadRuntime(device) {
  runtimes[device] ??= (async () => {
    const [js, mjs, wasm] = await Promise.all([
      loadFile("runtime", `${device}_js`, 1),
      loadFile("runtime", `${device}_mjs`, 1),
      loadFile("runtime", `${device}_wasm`, device === "gpu" ? 2 : 1),
    ]);
    return { js, mjs, wasm };
  })();
  runtimes[device].catch(() => { delete runtimes[device]; });
  return runtimes[device];
}
