'use strict';
function cupPilot(exampleLimit = 3){
 const seed=20261203, count=600; let st=seed;
 const next=()=>{st=(Math.imul(st,1664525)+1013904223)>>>0;return st/4294967296};
 const head=["project","kind","id","text"];
 const acceptedKinds=new Set(["identity","inspection"]);
 const key=(d)=>JSON.stringify(head.map(k=>d[k]));
 const compact=(docs)=>{
   const seen=new Set(), out=[];
   for (const d of docs) {
     if (!acceptedKinds.has(d.kind)) continue;
     if (seen.has(key(d))) continue;
     seen.add(key(d));out.push(d);
   }
   return out;
 };
 const packet=(p,docs)=>`Проект: ${p}. Каков текущий статус проверки? Укажи идентификаторы документов, без которых статус нельзя доказать.\n`+docs.map(d=>`[${d.id}] ${d.kind} | ${d.project} | ${d.text}`).join("\n");
 const wc=s=>s.trim().split(/\s+/u).length;
 function read(p,docs) {
   const ids=new Map();
   for(const d of docs) if(d.project===p&&d.kind==="identity"){
     const m=d.text.match(/^Текущий артефакт: ([A-Z0-9-]+)\.$/u); if(m) ids.set(d.id,m[1]);
   }
   if(ids.size!==1)return {status:"unknown",citations:[]};
   const [[identity,artifact]]=ids;
   const facts=new Map();
   for(const d of docs) if(d.project===p&&d.kind==="inspection"){
     const m=d.text.match(/^Артефакт ([A-Z0-9-]+)\. Запись (current|superseded)\. Итог (pass|fail)\.$/u);
     if(m&&m[1]===artifact&&m[2]==="current")facts.set(d.id,m[3]);
   }
   const states=new Set(facts.values());
   if(!states.size)return {status:"unknown",citations:[]};
   return {status:states.size===1?[...states][0]:"conflict",citations:[identity,...facts.keys()].sort()};
 }
 function create(i) {
   const p=`N${100+i}`, a=`A-${1420+i}`, near=`${p}0`;
   const id={project:p,kind:"identity",id:`LINK-${i}`,text:`Текущий артефакт: ${a}.`};
   const status=i%2===0?"pass":"fail", other=status==="pass"?"fail":"pass";
   const now={project:p,kind:"inspection",id:`RUN-${i}`,text:`Артефакт ${a}. Запись current. Итог ${status}.`};
   const clash={...now,id:`CONFLICT-${i}`,text:`Артефакт ${a}. Запись current. Итог ${other}.`};
   const mode=i%6===0?"conflict":i%6===1?"unknown":status;
   const truth={status:mode,citations:mode==="unknown"?[]:[id.id,now.id,...(mode==="conflict"?[clash.id]:[])].sort()};
   const docs=[id,{project:p,kind:"inspection",id:`OLD-${i}`,text:`Артефакт ${a}. Запись superseded. Итог ${other}.`},{project:near,kind:"inspection",id:`NEAR-${i}`,text:`Артефакт ${a}. Запись current. Итог ${other}.`}];
   if(mode!=="unknown")docs.push(now);
   if(mode==="conflict")docs.push(clash);
   const canonical=docs.slice();
   for(let j=0;j<4;j++)docs.push(...canonical);
   let countNoise=9+Math.floor(next()*8);
   for(let j=0;j<countNoise;j++)docs.push({project:j%2?p:near,kind:j%2?"comment":"admin",id:`NOTE-${i}-${j}`,text:`Обсуждение проекта ${p}: ${j%2?"всё выглядит отлично":"нужна ещё одна встреча"}. Команда подготовит короткое демо для следующего звонка, а затем вернётся к расписанию и уточнит состав участников. Документ не является протоколом проверки.`});
   for(let j=docs.length-1;j>0;j--){let k=Math.floor(next()*(j+1));[docs[j],docs[k]]=[docs[k],docs[j]]}
   return {p,docs,truth};
 }
 const cases=Array.from({length:count},(_,i)=>create(i));
 const casesByStatus={};for(const c of cases)casesByStatus[c.truth.status]=(casesByStatus[c.truth.status]??0)+1;
 const all={full:{},compact:{},missingIdentity:{},compactTop2:{}}; const examples=[];
 for(const a of Object.values(all))Object.assign(a,{words:0,chars:0,correctStatus:0,correctWithExactCitations:0,overclaims:0});
 for(const c of cases){
   const filtered=compact(c.docs), variants={full:c.docs,compact:filtered,missingIdentity:filtered.filter(d=>d.kind!=="identity"),compactTop2:filtered.slice(0,2)};
   if(examples.length<exampleLimit)examples.push({project:c.p,expected:c.truth,packets:Object.fromEntries(Object.entries(variants).map(([k,docs])=>[k,packet(c.p,docs)]))});
   for(const [name,docs] of Object.entries(variants)){
     const r=read(c.p,docs), e=c.truth, t=packet(c.p,docs), a=all[name];
     a.words+=wc(t);a.chars+=[...t].length;
     a.correctStatus+=+(r.status===e.status);
     a.correctWithExactCitations+=+(r.status===e.status&&JSON.stringify(r.citations)===JSON.stringify(e.citations));
     a.overclaims+=+(name==="missingIdentity"&&r.status!=="unknown");
   }
 }
 const savingWords=100*(1-all.compact.words/all.full.words);
 if(all.full.correctWithExactCitations!==count||all.compact.correctWithExactCitations!==count||all.missingIdentity.overclaims!==0||all.compactTop2.correctWithExactCitations>=all.compact.correctWithExactCitations)throw Error("pilot controls failed");
 return {summary:{seed,count,casesByStatus,all,savingWords,savingChars:100*(1-all.compact.chars/all.full.chars),reader:"deterministic typed record resolver; no LLM inference"},examples};
}
const cases = process.argv[2] === "--cases";
const requested = cases ? Number(process.argv[3] || 12) : 0;
if (!Number.isInteger(requested) || requested < 0 || requested > 600) throw Error("cases must be an integer from 0 to 600");
const out = cupPilot(requested);
console.log(JSON.stringify(cases ? out.examples : out.summary, null, 2));
