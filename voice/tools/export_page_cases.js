// Export the cases the web page sends to the engine into voice/page_cases.json, for tests and --script.
// Run after editing a case:  node voice/tools/export_page_cases.js
const vm = require("vm"), fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, "..", "..");
const js = fs.readFileSync(path.join(root, "nextpatient-mock.html"), "utf8").split("<script>").pop().split("</script>")[0];
const data = js.slice(js.indexOf("/* ---------- PERSONAS"), js.indexOf("/* ---------- ROTATIONS"));
const bridge = js.slice(js.indexOf("const ENG_TTS="), js.indexOf("function engUrl")) + js.slice(js.indexOf("function engCase"), js.indexOf("function engControls"));
const out = vm.runInNewContext(`let pid; const P = () => PERSONAS[pid];\n${data}\n${bridge}
JSON.stringify(Object.keys(PERSONAS).map(id => { pid = id; CASE = CASES[PERSONAS[id].case]; return engCase(); }), null, 1)`, {});
fs.writeFileSync(path.join(root, "voice", "page_cases.json"), out + "\n");
console.log(`Wrote ${JSON.parse(out).length} cases to voice/page_cases.json`);
