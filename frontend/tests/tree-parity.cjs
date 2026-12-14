// Read one JSON array of specs on stdin; report the tree used by the browser.
const fs = require('node:fs');
const Module = require('node:module');
const path = require('node:path');
const ts = require('typescript');
const filename = path.resolve(__dirname, '../app/tutor-markdown.tsx');
const compiled = new Module(filename, module);
compiled.filename = filename;
compiled.paths = Module._nodeModulePaths(path.dirname(filename));
compiled._compile(ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: {
  jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020,
}}).outputText, filename);
const specs = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(specs.map((source) => compiled.exports.parseTutorTree(source))));
