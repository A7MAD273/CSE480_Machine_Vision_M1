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

// Returns the base64 pieces of one file and forgets them, so the memory can be freed.
async function loadParts(folder, name, count) {
  const texts = [];
  for (let i = 0; i < count; i++) {
    await addScript(`${folder}/${name}.${i}.js`);
    texts.push(petParts[`${name}.${i}`]);
    delete petParts[`${name}.${i}`];
  }
  return texts;
}

let runtimePromise = null;

// The runtime is shared by all networks, so it is loaded once.
function loadRuntime() {
  runtimePromise ??= (async () => ({
    js: await loadParts("runtime", "ort_js", 1),
    mjs: await loadParts("runtime", "ort_mjs", 1),
    wasm: await loadParts("runtime", "ort_wasm", 1),
  }))();
  return runtimePromise;
}
