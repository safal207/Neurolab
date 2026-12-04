'use strict';
function runSocrates() {
  const N=12, pri=.8, reps=800;
  const seed={train:2026120301,val:2026120302,test:2026120303,boot:361103};
  function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
  const avg=(a)=>a.reduce((s,x)=>s+x,0)/a.length;
  const dot=(x,w)=>x.reduce((s,a,j)=>s+a*w[j],0);
  const sigmoid=x=>1/(1+Math.exp(-Math.max(-40,Math.min(40,x))));
  const integer=(r,n)=>Math.floor(r()*n);
  function dataset(npairs,split){
    const R=rng(seed[split]), out=[];
    const stats={pairs:npairs,uncertainWithOppositeCompletion:0,decisivePairs:0,masks:{}};
    for(let i=0;i<npairs;i++){
      const n=split==="test"?6:3+integer(R,3);
      let inds=Array.from({length:N},(_,j)=>j);
      for(let j=N-1;j>0;j--){let b=integer(R,j+1);[inds[j],inds[b]]=[inds[b],inds[j]]}
      let hidden=new Set(inds.slice(0,n)), h=inds.slice(0,n).map(()=>1+integer(R,3)), visible=inds.slice(n).map(()=>1+integer(R,3));
      const threshold=integer(R,7)-3, slack=h.reduce((a,b)=>a+b), sd=Math.sqrt(h.reduce((a,b)=>a+b*b,0));
      const mask=[...hidden].sort((a,b)=>a-b).join(",");
      stats.masks[mask]=(stats.masks[mask]??0)+1;
      const candidates=[[],[]];
      for(let v=0;v<(1<<visible.length);v++){
        const s=visible.reduce((sum,w,j)=>sum+((v>>j)&1?1:-1)*w,0);
        const margin=s-threshold;
        const ans=margin-slack>=0||margin+slack<0;
        candidates[+ans].push(margin);
      }
      for(let a=0;a<2;a++){
        // Keep the paired masks; avoid ambiguous supervision by requiring constructed examples from both buckets.
        if(!candidates[a].length){ break; }
        if(a===0&&!candidates[1].length) break;
        const m=candidates[a][integer(R,candidates[a].length)]; let poss=0;
        for(let v=0;v<(1<<n);v++){
          const total=h.reduce((sum,w,j)=>sum+((v>>j)&1?1:-1)*w,m);
          if(total>=0)poss++;
        }
        const certified=poss===0||poss===(1<<n);
        if(certified!==!!a)throw Error("answerability oracle disagrees with enumeration");
        if(!certified)stats.uncertainWithOppositeCompletion++;
        const actual=integer(R,1<<n), outcome=h.reduce((sum,w,j)=>sum+((actual>>j)&1?1:-1)*w,m)>=0;
        const pred=m>=0; const signCorrect=outcome===pred;
        const margin=Math.abs(m+.5), features=[1,margin/(2*sd),margin/12,slack/18,n/8,sd/8,pred?1:0,Math.abs(threshold)/5];
        out.push({pair:i,a,correct:+signCorrect, oracleError:Math.min(poss,(1<<n)-poss)/(1<<n),features});
      }
    }
    const count=out.length/2; stats.decisivePairs=count; stats.pairsDiscarded=npairs-count;
    const remap=new Map();for(let x of out){if(!remap.has(x.pair))remap.set(x.pair,remap.size);x.pair=remap.get(x.pair);}
    return {out,stats};
  }
  function fit(data,idx,target,use=x=>true) {
    const rows=data.filter(use).map(x=>[idx.map(j=>x.features[j]),target(x)]), beta=idx.map(()=>0);
    for(let k=0;k<1200;k++){
      const g=beta.map(()=>0);
      for(const [x,y] of rows){
        const err=sigmoid(dot(x,beta))-y;
        for(let j=0;j<x.length;j++)g[j]+=err*x[j];
      }
      for(let j=0;j<beta.length;j++)beta[j]-=.8*(g[j]/rows.length+(j?0.00015*beta[j]:0));
    }
    return x=>sigmoid(dot(idx.map(j=>x.features[j]),beta));
  }
  const train=dataset(5000,"train"), val=dataset(1800,"val"), test=dataset(5000,"test");
  const x=train.out, v=val.out, t=test.out; const masksets=Object.keys(test.stats.masks);
  if(masksets.some(m=>m in train.stats.masks||m in val.stats.masks))throw Error("test mask leaked");
  const all=[0,1,2,3,4,5,6,7];
  const standard=fit(x,[0,1],p=>p.correct), strong=fit(x,all,p=>p.correct), miss=fit(x,[0,4],p=>p.correct);
  const ans=fit(x,all,p=>p.a), confidentIfAmbiguous=fit(x,all,p=>p.correct,p=>!p.a);
  const learned=p=>1-(1-ans(p))*(1-confidentIfAmbiguous(p));
  const models={standard,strong,missingness:miss,answerability:learned,oracle:p=>1-p.oracleError};
  const ordered=(rows,f)=>rows.map((row,i)=>({row,s:f(row),i})).sort((a,b)=>b.s-a.s||a.i-b.i);
  const rank={}; const summaries={}; const cover=[.5,.65,.8,.9,1];
  function stats(list, allRows){
    const a=allRows.filter(x=>x.a).length;
    return {coverage:list.length/allRows.length,risk:1-avg(list.map(x=>x.correct)),answerableCorrectAccepted:list.filter(x=>x.a&&x.correct).length/a};
  }
  for(const [name,fn] of Object.entries(models)){
    rank[name]=ordered(t,fn);
    const vRank=ordered(v,fn), cutoff=vRank[Math.floor(vRank.length*pri)-1].s;
    const fixed=rank[name].filter(z=>z.s>=cutoff).map(z=>z.row);
    summaries[name]={curve:cover.map(c=>stats(rank[name].slice(0,Math.floor(t.length*c)).map(z=>z.row),t)),validationFixedThreshold:stats(fixed,t),cutoff};
  }
  const sr=rank.strong, ar=rank.answerability;
  const numberOfPairs=t.length/2;
  const pairWeights=new Int32Array(numberOfPairs);
  const R=rng(seed.boot);
  function weighted(r){let left=Math.floor(t.length*pri),err=0,count=left;for(const {row} of r){const take=Math.min(left,pairWeights[row.pair]);left-=take;err+=take*(1-row.correct);if(!left)break}return err/count;}
  const draws=[];
  for(let b=0;b<reps;b++){pairWeights.fill(0);for(let i=0;i<numberOfPairs;i++)pairWeights[integer(R,numberOfPairs)]++;draws.push(100*(weighted(ar)-weighted(sr)));}
  draws.sort((a,b)=>a-b);
  const result={targetCoverage:pri,coverageGrid:cover,seeds:seed,counts:{train:train.stats.decisivePairs,val:val.stats.decisivePairs,test:numberOfPairs},testExamples:t.length,maskedFractionTest:.5,discardedPairs:{train:train.stats.pairsDiscarded,val:val.stats.pairsDiscarded,test:test.stats.pairsDiscarded},disjointMaskPatternCounts:{train:Object.keys(train.stats.masks).length,val:Object.keys(val.stats.masks).length,test:masksets.length},validatedOppositeCompletionCount:test.stats.uncertainWithOppositeCompletion,metrics:summaries,primary:{deltaRiskPP:100*(summaries.answerability.curve[2].risk-summaries.strong.curve[2].risk),ci95PP:[draws[Math.floor(.025*reps)],draws[Math.floor(.975*reps)]],deltaAnswerableCorrectAcceptedPP:100*(summaries.answerability.curve[2].answerableCorrectAccepted-summaries.strong.curve[2].answerableCorrectAccepted)}};
  result.pass=result.primary.deltaRiskPP<=-2&&result.primary.ci95PP[1]<0&&result.primary.deltaAnswerableCorrectAcceptedPP>=-1;
  return result;
}
console.log(JSON.stringify(runSocrates(), null, 2));
