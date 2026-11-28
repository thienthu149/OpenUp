// Export the built-in cases from nextpatient-mock.html to voice/cases.json (regexes become source strings).
// The web app stays the single source of truth. Run after editing a case:  node voice/tools/export_cases.js
const fs = require("fs");
const path = require("path");

const root = path.resolve(__dirname, "..", "..");
const html = fs.readFileSync(path.join(root, "nextpatient-mock.html"), "utf8");
const js = html.split("<script>")[1].split("</script>")[0];
const start = js.indexOf("const K={");
const end = js.indexOf("const EMP=");
if (start < 0 || end < 0) throw new Error("Could not find the case data in nextpatient-mock.html");

const BUILTIN = new Function(js.slice(start, end) + "\nreturn BUILTIN;")();
const out = JSON.stringify(BUILTIN, (k, v) => (v instanceof RegExp ? v.source : v), 1);
const dest = path.join(root, "voice", "cases.json");
fs.writeFileSync(dest, out + "\n");
console.log(`Wrote ${BUILTIN.length} cases to ${path.relative(root, dest)}`);
