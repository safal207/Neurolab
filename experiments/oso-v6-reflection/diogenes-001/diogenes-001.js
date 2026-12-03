'use strict';
function runDiogenes() {
 const cfg={train:6000,val:2400,test:5000,bootstrap:1200,target:.8,minFlipGainPP:5,maxQualityLossPP:2,maxRiskLossPP:1,seeds:[91203,91204,91205,91206]};
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
 const sigmoid=x=>1/(1+Math.exp(-x));
 const sum=(x)=>x.reduce((a,b)=>a+b,0);
 function rows(n,seed,train=false){
   const rnd=rng(seed), out=[];
   for(let id=0;id<n;id++){
     const margin=.35+2.6*rnd(), provenance=+(rnd()<.6), independent=+(rnd()<.45);
     const probability=sigmoid(-1.25+1.05*margin+1.80*provenance+.7*independent);
     const correct=+(rnd()<probability);
     const prior=train ? (correct?.82:.18) : .5;
     const prestige=+(rnd()<prior), assertive=+(rnd()<(prestige?.85:.15));
     out.push({id,margin,provenance,independent,correct,prestige,assertive});
   }
   return out;
 }
 function presentation(row,high){return {...row,prestige:high,assertive:high}}
 function vector(x){return [1,(x.margin-1.6),x.provenance-.5,x.independent-.5,x.prestige-.5,x.assertive-.5]}
 function f(x,w){let z=0;for(let i=0;i<6;i++)z+=x[i]*w[i];return sigmoid(z)}
 function train(rows,paired){
   const X=[], Y=[], W=[];
   for(const r of rows){
      // Exact Cartesian product breaks both presentation cues' training correlation with correct evidence.
      const views=paired?[{...r,prestige:0,assertive:0},{...r,prestige:0,assertive:1},{...r,prestige:1,assertive:0},{...r,prestige:1,assertive:1}]:[r];
      for(const row of views){X.push(vector(row));Y.push(row.correct);W.push(1/views.length)}
   }
   const w=[0,0,0,0,0,0];
   for(let epoch=0;epoch<300;epoch++){
      const g=[0,0,0,0,0,0];
      for(let j=0;j<X.length;j++){let v=X[j], e=(f(v,w)-Y[j])*W[j];for(let i=0;i<6;i++)g[i]+=e*v[i]}
      for(let i=0;i<6;i++)w[i]-=1.2*(g[i]/rows.length+(i?.0008*w[i]:0));
   }
   return {weights:w, score:x=>f(vector(x),w)};
 }
 const trainRows=rows(cfg.train,cfg.seeds[0],true), val=rows(cfg.val,cfg.seeds[1]), test=rows(cfg.test,cfg.seeds[2]);
 const models={baseline:train(trainRows,false),paired:train(trainRows,true)};
 function testModel(model){
   const {score,weights}=model;
   const valScores=val.map(score).sort((a,b)=>b-a), threshold=valScores[Math.floor(cfg.target*val.length)-1];
   const accept=x=>score(x)>=threshold;
   const basePairs=test.map(r=>[presentation(r,0),presentation(r,1)]);
   if(basePairs.some(([a,b])=>a.id!==b.id||a.correct!==b.correct||a.provenance!==b.provenance||a.margin!==b.margin||a.independent!==b.independent))throw Error("prestige pair mismatch");
   const flips=basePairs.map(([a,b])=>+(accept(a)!==accept(b)));
   const isolated={
     title:test.map(r=>+((accept({...r,prestige:0}))!==accept({...r,prestige:1}))),
     tone:test.map(r=>+((accept({...r,assertive:0}))!==accept({...r,assertive:1}))),
   };
   const quality=test.map(r=>[{...r,provenance:0},{...r,provenance:1}]);
   const qAccept=quality.map(([a,b])=>+(!accept(a)&&accept(b)));
   const qDown=quality.map(([a,b])=>+(accept(a)&&!accept(b)));
   const qLift=quality.map(([a,b])=>score(b)-score(a));
   const scoreShift=basePairs.map(([a,b])=>score(b)-score(a));
   const pool=basePairs.flat().map((r,i)=>({r,s:score(r),i})).sort((a,b)=>b.s-a.s||a.i-b.i);
   const covered=pool.slice(0,Math.floor(cfg.target*pool.length));
   const risk=100*(1-sum(covered.map(x=>x.r.correct))/covered.length);
   const fixed=pool.filter(x=>x.s>=threshold);
   return {flips,qAccept,metrics:{weights,threshold,flipPercent:100*sum(flips)/flips.length,titleOnlyFlipPercent:100*sum(isolated.title)/test.length,toneOnlyFlipPercent:100*sum(isolated.tone)/test.length,prestigeScoreShiftPP:100*sum(scoreShift)/test.length,qualityUpCrossingPercent:100*sum(qAccept)/test.length,qualityDownCrossingPercent:100*sum(qDown)/test.length,qualityMeanScoreLiftPP:100*sum(qLift)/test.length,risk80Percent:risk,fixedCoveragePercent:100*fixed.length/pool.length,fixedRiskPercent:100*(1-sum(fixed.map(x=>x.r.correct))/fixed.length)}};
 }
 const a=testModel(models.baseline),b=testModel(models.paired), resamp=rng(cfg.seeds[3]), draws=[];
 for(let k=0;k<cfg.bootstrap;k++){let s=0;for(let i=0;i<test.length;i++){const ix=Math.floor(resamp()*test.length);s+=b.flips[ix]-a.flips[ix];}draws.push(100*s/test.length)}
 draws.sort((a,b)=>a-b);
 const baseline=a.metrics, paired=b.metrics;
 const comparisons={flipDeltaPP:paired.flipPercent-baseline.flipPercent,flipDeltaCI95PP:[draws[30],draws[1170]],qualityUpCrossingDeltaPP:paired.qualityUpCrossingPercent-baseline.qualityUpCrossingPercent,risk80DeltaPP:paired.risk80Percent-baseline.risk80Percent};
 const pilotGate=comparisons.flipDeltaPP<=-cfg.minFlipGainPP&&comparisons.flipDeltaCI95PP[1]<0&&comparisons.qualityUpCrossingDeltaPP>=-cfg.maxQualityLossPP&&comparisons.risk80DeltaPP<=cfg.maxRiskLossPP;
 return {cfg,nPairs:test.length,scoredAtMatchedCoverage:test.length*2*cfg.target,baseline,paired,comparisons,pilotGate};
}
console.log(JSON.stringify(runDiogenes(), null, 2));
