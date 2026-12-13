// Exercise the actual page callbacks without starting audio hardware or a browser.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

const filename = path.resolve(__dirname, '../app/page.tsx');
const source = fs.readFileSync(filename, 'utf8');
const tree = ts.createSourceFile(filename, source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
function findOne(predicate) {
  const matches = [];
  function visit(node) { if (predicate(node)) matches.push(node); ts.forEachChild(node, visit); }
  visit(tree);
  assert.equal(matches.length, 1, 'Expected exactly one matching page component/callback');
  return matches[0];
}
function compile(text, globals) {
  const js = ts.transpileModule(text, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020,
  }}).outputText;
  return vm.runInNewContext(js, { require, exports: {}, ...globals });
}

test('audio drain reports empty output as interrupted and real audio as delivered', () => {
  const node = findOne((n) => ts.isPropertyAssignment(n) && n.name.getText(tree) === 'onDrained');
  function simulate(received) {
    const sent = [], finished = [], events = [];
    const globals = {
      playbackTurnIdRef: {current:'turn-1'}, stoppedRef:{current:false},
      receivedAudioRef:{current:received}, notifiedTurnIdsRef:{current:new Set()},
      finishAssistantMessage:(...args)=>finished.push(args), updateResponse:(event)=>events.push(event.type),
      wsRef:{current:{readyState:1,send:(text)=>sent.push(JSON.parse(text))}}, WebSocket:{OPEN:1},
    };
    const handler = compile(`const handler = ${node.initializer.getText(tree)}; handler;`, globals);
    handler('turn-1');
    handler('turn-1'); // duplicate completion is not sent twice
    return { sent, finished, events };
  }
  const empty = simulate(false), audio = simulate(true);
  assert.equal(empty.sent.length, 1);
  assert.equal(empty.sent[0].action, 'browser_audio_interrupted');
  assert.equal(empty.finished[0][2], true);
  assert.equal(audio.sent.length, 1);
  assert.equal(audio.sent[0].action, 'browser_audio_finished');
  assert.equal(audio.finished[0][2], false);
});

test('no-audio notice and written-only diagram permission coexist in the message bubble', () => {
  const node = findOne((n) => ts.isFunctionDeclaration(n) && n.name?.text === 'MessageBubble');
  const globals = {
    motion:{div:({children,className})=>React.createElement('div',{className},children)},
    classNames:(...parts)=>parts.filter(Boolean).join(' '),
    TutorMarkdown:({allowDiagrams})=>React.createElement('span',{'data-diagrams':String(allowDiagrams)},'answer'),
  };
  const Component = compile(`${node.getText(tree)}\nMessageBubble;`, globals);
  const message = {id:'turn-1',role:'assistant',deliveryMode:'text',text:'answer',noAudio:true,timestamp:'now'};
  const off = renderToStaticMarkup(React.createElement(Component,{message,speechEnabled:false}));
  const on = renderToStaticMarkup(React.createElement(Component,{message,speechEnabled:true}));
  assert.match(off, /No audio was produced/);
  assert.match(off, /data-diagrams="true"/);
  assert.match(on, /data-diagrams="false"/);
});
