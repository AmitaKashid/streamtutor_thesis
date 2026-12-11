import test from 'node:test';
import assert from 'node:assert/strict';
import { createSynchronizedPlayback } from '../app/synchronized-playback.mjs';

function fixture(t) {
  const nodes = [], text = [], errors = [];
  let output = 0;
  const ctx = {
    state: 'running', currentTime: 0, destination: {},
    getOutputTimestamp: () => ({contextTime: output}),
    createBufferSource() {
      const node = {connect(){}, start(at){this.at = at;}, stop(){}, onended:null};
      nodes.push(node); return node;
    },
  };
  const player = createSynchronizedPlayback({
    getContext: () => ctx, onText: (_id, value) => text.push(value),
    onDrained: () => {}, onError: (_id, error) => errors.push(error.message),
  });
  t.after(() => player.clear());
  return {player, ctx, nodes, text, errors, setOutput: value => {output = value;}};
}
const packet = (id, offset, frames=100) => ({segmentId:id, offset, frames, rate:1000});
const buffer = (seconds=.1) => ({duration:seconds});

test('buffered PCM starts only after the segment finishes and words follow the output clock', async (t) => {
  const {player, nodes, text, setOutput} = fixture(t);
  player.start('turn');
  player.startSegment('turn', 's', 'Hello world. ', 'acoustic', true);
  player.enqueueAudio('turn', buffer(), '', [], packet('s',0));
  player.enqueueAudio('turn', buffer(), '', [], packet('s',100));
  player.updateWords('turn','s',[{text:'Hello ',start:0,end:.08},{text:'world. ',start:.1,end:.18}]);
  assert.equal(nodes.length, 0);
  assert.deepEqual(text, []);
  player.endSegment('turn','s',200,1000);
  assert.deepEqual(nodes.map(node => node.at), [0, .1]);
  setOutput(.05); await new Promise(resolve => setTimeout(resolve, 25));
  assert.deepEqual(text, ['Hello ']);
  setOutput(.15); await new Promise(resolve => setTimeout(resolve, 25));
  assert.deepEqual(text, ['Hello ', 'world. ']);
});

test('a later incomplete segment waits even when the previous segment finishes', (t) => {
  const {player, nodes, ctx} = fixture(t);
  player.start('turn');
  player.startSegment('turn','one','One ','acoustic',true);
  player.enqueueAudio('turn',buffer(),'',[],packet('one',0));
  player.endSegment('turn','one',100,1000);
  player.startSegment('turn','two','Two ','acoustic',true);
  player.enqueueAudio('turn',buffer(),'',[],packet('two',0));
  assert.equal(nodes.length,1);
  ctx.currentTime=.1;
  nodes[0].onended();
  assert.equal(nodes.length,1);
  player.endSegment('turn','two',100,1000);
  assert.equal(nodes.length,2);
});

test('cancelling while buffering never plays a stale segment', (t) => {
  const {player, nodes} = fixture(t);
  player.start('old');
  player.startSegment('old','s','Old.','acoustic',true);
  player.enqueueAudio('old',buffer(),'',[],packet('s',0));
  player.clear();
  player.start('new');
  player.endSegment('old','s',100,1000);
  assert.equal(nodes.length,0);
});

test('a missing segment end reports an error instead of waiting forever', (t) => {
  const {player, errors} = fixture(t);
  player.start('turn');
  player.startSegment('turn','s','Hello','acoustic',true);
  player.enqueueAudio('turn',buffer(),'',[],packet('s',0));
  player.finish('turn');
  assert.match(errors[0], /before a buffered segment completed/);
});

test('immediate streaming remains available when buffering is disabled', (t) => {
  const {player,nodes} = fixture(t);
  player.start('turn');
  player.startSegment('turn','s','Hello','acoustic',false);
  player.enqueueAudio('turn',buffer(),'',[],packet('s',0));
  assert.equal(nodes.length,1);
});

test('a short startup buffer releases Kokoro before the segment ends and keeps words on the audio clock', async (t) => {
  const {player, nodes, text, setOutput} = fixture(t);
  player.start('turn');
  player.startSegment('turn', 's', 'Hello world. ', 'acoustic', true, .6);
  player.updateWords('turn', 's', [{text:'Hello ',start:0,end:.15}, {text:'world. ',start:.2,end:.4}]);
  player.enqueueAudio('turn', buffer(.2), '', [], packet('s',0,200));
  player.enqueueAudio('turn', buffer(.2), '', [], packet('s',200,200));
  assert.equal(nodes.length, 0);
  assert.deepEqual(text, []);
  player.enqueueAudio('turn', buffer(.2), '', [], packet('s',400,200));
  assert.equal(nodes.length, 3);
  setOutput(.1); await new Promise(resolve => setTimeout(resolve, 25));
  assert.deepEqual(text, ['Hello ']);
  setOutput(.3); await new Promise(resolve => setTimeout(resolve, 25));
  assert.deepEqual(text, ['Hello ', 'world. ']);
  player.endSegment('turn','s',600,1000);
});

test('a short segment releases at its end even below the startup target', (t) => {
  const {player, nodes} = fixture(t);
  player.start('turn');
  player.startSegment('turn', 's', 'Hi.', 'acoustic', true, .6);
  player.enqueueAudio('turn', buffer(.2), '', [], packet('s',0,200));
  assert.equal(nodes.length, 0);
  player.endSegment('turn','s',200,1000);
  assert.equal(nodes.length, 1);
});

test('a short CUDA buffer releases after its wait limit if the stream stalls', async (t) => {
  const {player, nodes, text, setOutput} = fixture(t);
  player.start('turn');
  player.startSegment('turn', 's', 'Hello', 'acoustic', true, .25, 30);
  player.updateWords('turn', 's', [{text:'Hello',start:0,end:.08}]);
  player.enqueueAudio('turn', buffer(.1), '', [], packet('s',0));
  assert.equal(nodes.length, 0);
  await new Promise(resolve => setTimeout(resolve, 70));
  assert.equal(nodes.length, 1);
  setOutput(.05); await new Promise(resolve => setTimeout(resolve, 25));
  assert.deepEqual(text, ['Hello']);
  player.endSegment('turn','s',100,1000);
});

test('a cancelled buffered turn cannot be revived by the timeout', async (t) => {
  const {player, nodes} = fixture(t);
  player.start('old');
  player.startSegment('old', 's', 'Old', 'segment', true, .25, 20);
  player.enqueueAudio('old', buffer(.1), '', [], packet('s',0));
  player.clear();
  player.start('new');
  await new Promise(resolve => setTimeout(resolve, 50));
  assert.equal(nodes.length, 0);
});

test('a released startup buffer still requires a segment end', (t) => {
  const {player, nodes, errors} = fixture(t);
  player.start('turn');
  player.startSegment('turn', 's', 'Hello', 'acoustic', true, .2);
  player.enqueueAudio('turn', buffer(.2), '', [], packet('s',0,200));
  assert.equal(nodes.length, 1);
  player.finish('turn');
  assert.match(errors[0], /before a buffered segment completed/);
});

test('a very long segment releases the buffer instead of growing without bound', (t) => {
  const {player,nodes} = fixture(t);
  player.start('turn');
  player.startSegment('turn','s','Long speech','acoustic',true);
  const originalWarn = console.warn;
  console.warn = () => {};
  try { player.enqueueAudio('turn',buffer(46),'',[],packet('s',0,46000)); }
  finally { console.warn = originalWarn; }
  assert.equal(nodes.length,1);
});
