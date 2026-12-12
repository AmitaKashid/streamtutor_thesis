import sys, os, json, time, hashlib, platform, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer
import pilot_utils as b

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser(description="Run the frozen slide retrieval comparisons")
parser.add_argument("--output-dir", type=Path, default=HERE / "local-results")
parser.add_argument("--offline", action="store_true", help="Use already cached model revisions only")
args = parser.parse_args()
WORK = args.output_dir
WORK.mkdir(parents=True, exist_ok=True)
PDF = ROOT / "data" / "pdfs"
pages, manifest=b.read_pages(PDF)
canonical,collapsed=b.canonical_pages(pages)
modelpaths={
 'small': ('BAAI/bge-small-en-v1.5','5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'),
 'base': ('BAAI/bge-base-en-v1.5','a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'),
 'e5': ('intfloat/e5-small-v2','ffb93f3bd4047442299a41ebb6fa998a38507c52')}
cache=WORK
from huggingface_hub import hf_hub_download
tokenizer_path=hf_hub_download('BAAI/bge-small-en-v1.5', 'tokenizer.json', revision=modelpaths['small'][1], local_files_only=args.offline)
tok=Tokenizer.from_file(tokenizer_path); tok.no_truncation(); tok.no_padding()
repairs=b.jread(b.ROOT/'verified_evidence.json')
layouts=b.build_layouts(pages,canonical,repairs,tok)
tests=b.records()
records=[]
embedtimes={}
# Compare candidate layouts and methods with same question texts.
torch.set_num_threads(4)
for name,(repo,rev) in modelpaths.items():
    print('MODEL',name,flush=True)
    t=time.perf_counter(); model=SentenceTransformer(repo,revision=rev,device='cpu',local_files_only=args.offline); print('load',time.perf_counter()-t,flush=True)
    qtexts=[('query: ' if name=='e5' else b.BGE_INSTRUCTION)+q['text'] for q in tests]
    qno=[q['text'] for q in tests]
    model.encode([qtexts[0]], normalize_embeddings=True,show_progress_bar=False)
    timings=[]; qvec=[]
    for q in qtexts:
        start=time.perf_counter(); qvec.append(model.encode(q,normalize_embeddings=True,show_progress_bar=False)); timings.append((time.perf_counter()-start)*1000)
    qvec=np.array(qvec,dtype=np.float32)
    embedtimes[name]={'p50_ms':float(np.percentile(timings,50)),'p95_ms':float(np.percentile(timings,95)),'n':len(timings),'threads':4}
    qvec_no=model.encode(qno,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype('float32') if name=='small' else None
    if name=='small':
        z=np.load(ROOT/'data/index/bge_small_slide_level.npz',allow_pickle=True)
        mapping={x[0]:alias for alias,x in b.DECKS.items()}
        chunks=[]
        for sid,pdf,num,title in zip(z['slide_ids'],z['source_pdfs'],z['slide_numbers'],z['titles']):
            chunks.append(b.Chunk(str(sid),(f'{mapping[str(pdf)]}:{int(num)}',),'',''))
        lengths=[0]*len(chunks); ranks=np.argsort(-(qvec_no@z['vecs'].T),axis=1,kind='stable')
        for q,rank in zip(tests,ranks):
            metrics,ids,sources=b.score_retrieval(chunks,rank.tolist(),q,lengths)
            records.append(dict(config='current/bge-small/dense-no-prefix',id=q['id'],stratum=q['stratum'],input=q['input'],gold_groups=[sorted(x) for x in q['groups']],metrics=metrics,ranked_sources=sources))
    chosen=list(layouts) if name=='small' else ['slide','slide-repaired']
    for layout in chosen:
        chunks=layouts[layout]; texts=[(('passage: ' if name=='e5' else '')+x.text) for x in chunks]
        key=hashlib.sha256(json.dumps([name,rev,texts],ensure_ascii=False).encode()).hexdigest()[:16]
        f=cache/f'vecs-{name}-{layout}-{key}.npy'
        if f.exists(): vec=np.load(f)
        else:
            t=time.perf_counter(); vec=model.encode(texts,batch_size=24,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype('float32'); np.save(f,vec); print('INDEX',layout,len(texts),round(time.perf_counter()-t,2),flush=True)
        if name=='small' and layout=='slide-repaired':
            selected = cache/'selected-doc-vecs.npy'
            np.save(selected,vec)
            ordered = json.dumps([c.text for c in chunks], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            (cache/'selected-doc-vecs.json').write_text(json.dumps({
                'embedding_model':repo, 'embedding_revision':rev,
                'ordered_index_text_sha256':hashlib.sha256(ordered).hexdigest(),
                'vectors_sha256':hashlib.sha256(selected.read_bytes()).hexdigest()
            },indent=2)+'\n',encoding='utf-8')
        lexical=b.BM25([x.text for x in chunks]); lengths=[b.length(tok,x.context) for x in chunks]
        dense=np.argsort(-(qvec@vec.T),axis=1,kind='stable')
        for q,dr in zip(tests,dense):
            dr=dr.tolist(); sparse=lexical.rank(q['text'])
            methods={'dense':dr}
            if layout in ('slide','slide-repaired'):
                methods.update({'bm25':sparse,'rrf10':b.rrf(dr,sparse,constant=10),'rrf60':b.rrf(dr,sparse,constant=60)})
            for method,ranking in methods.items():
                ranking=b.distinct_contexts(ranking,chunks,layout)
                metrics,ids,sources=b.score_retrieval(chunks,ranking,q,lengths)
                records.append(dict(config=f'{name}/{layout}/{method}',id=q['id'],stratum=q['stratum'],input=q['input'],gold_groups=[sorted(x) for x in q['groups']],metrics=metrics,ranked_sources=sources))
    del model
summary=b.summarize(records)
(cache/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
(cache/'per_query.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
(cache/'runtime.json').write_text(json.dumps({'query_encode':embedtimes,'platform':platform.platform(),'processor':platform.processor(),'torch':torch.__version__,'threads':4},indent=2)+'\n')
(cache/'corpus.json').write_text(json.dumps({'inputs':manifest,'pages':len(pages),'collapsed':collapsed,'excluded':[p.source for p in canonical if p.navigation or not p.clean],'repairs':list(repairs),'layouts':{k:len(v) for k,v in layouts.items()}},indent=2)+'\n')
# Save exact selected layout with full provenance for production index creation.
(cache/'slide-repaired.jsonl').write_text(''.join(json.dumps({'id':c.id,'pages':c.pages,'index_text':c.text,'context':c.context},ensure_ascii=False)+'\n' for c in layouts['slide-repaired']))
print('DONE',len(records),'rows')
for row in summary:
    if row['stratum']=='all' and row['input']=='clean': print(row['config'],row['complete@2_count'],'/',row['n'],'mrr',round(row['mrr@10'],3),'complete5',row['complete@5_count'],flush=True)
