import json
from itertools import product
from pathlib import Path
KEYS=('версия','место','условия','ситуация')
BASE=dict(zip(KEYS,('v1','стенд A','обычная сеть','первая попытка')))
VALUES=('v2','стенд B','сеть с задержкой','повтор после обрыва')
def ev(kind,**kwargs): return dict(kind=kind,**kwargs)
def trajectory(field,variant):
    curr={**BASE,field:VALUES[KEYS.index(field)]}
    result='FAIL' if variant%2 else 'PASS'
    opposite='PASS' if result=='FAIL' else 'FAIL'
    start=[(ev('open',context=BASE,epoch='a'),'WAIT'),(ev('fact',epoch='a',status='PASS',id='old-sign'),'PASS'),
           (ev('open',context=curr,epoch='b'),'WAIT'),(ev('fact',epoch='a',status='PASS',id='late-old'),'WAIT'),
           (ev('hint',epoch='b',status=opposite),'WAIT'),(ev('fact',epoch='b',context=BASE,status=opposite,id='wrong-context'),'WAIT'),(ev('fact',epoch='b',status=result,id='b-sign'),'PASS' if result=='PASS' else 'FAIL')]
    if variant in (0,1): # Same ID, same content: delivery retry does not change the result.
       end=[(ev('fact',epoch='b',status=result,id='b-sign'),result),(ev('caption',text='Новые слова, те же факты'),result)]
    elif variant in (2,3): # Equal valid conflicting results, then explicitly retract one.
       end=[(ev('fact',epoch='b',status=opposite,id='b-conflict'),'REVIEW'),(ev('retract',epoch='b',id='b-conflict'),result)]
    else: # Return to old coordinates with a new attempt; a past approval does not apply.
       end=[(ev('open',context=BASE,epoch='c'),'WAIT'),(ev('fact',epoch='c',status=opposite,id='c-sign'),opposite)]
    for e,_ in start+end:
        if e['kind']=='fact' and 'context' not in e: e['context']=curr if e['epoch']=='b' else BASE
    return dict(field=field,variant=variant,steps=start+end)
def run(t,mode):
    live=None; opened={}; facts={}; last='WAIT'; out=[]
    for event,gold in t['steps']:
        kind=event['kind']
        if kind=='open':
            live=event['epoch']; opened[live]=event['context']
        elif kind=='fact':
            last=event['status']
            if mode!='context+proof' or event['context']==opened.get(event['epoch']):
                facts.setdefault(event['epoch'],{})[event['id']]=event['status']
        elif kind=='retract':
            facts.get(event['epoch'],{}).pop(event['id'],None)
        current=facts.get(live,{})
        if mode=='carry': result=last
        elif mode=='scope-last': result=next(reversed(current.values()),'WAIT')
        else:
            ss=set(current.values())
            result='REVIEW' if len(ss)>1 else next(iter(ss),'WAIT')
        out.append(dict(event=event,expected=gold,actual=result))
    return out
def metrics(rows):
    return dict(n=len(rows),correct=sum(x['expected']==x['actual'] for x in rows),
           premature=sum(x['expected']=='WAIT' and x['actual'] in ('PASS','FAIL') for x in rows),
           delayed=sum(x['expected'] in ('PASS','FAIL') and x['actual']=='WAIT' for x in rows),
           missed_conflict=sum(x['expected']=='REVIEW' and x['actual']!='REVIEW' for x in rows),
           stale_on_first_new=sum(x['event']['kind']=='open' and x['event']['epoch']=='b' and x['actual']!='WAIT' for x in rows))
def main():
    trajectories=[trajectory(f,v) for f,v in product(KEYS,range(6))]
    m={k:[x for t in trajectories for x in run(t,k)] for k in ('carry','scope-last','context+proof')}
    ms={k:metrics(rows) for k,rows in m.items()}
    assert len(trajectories)==24 and ms['context+proof']['correct']==216
    assert ms['context+proof']['premature']==ms['context+proof']['delayed']==ms['context+proof']['missed_conflict']==0
    payload=dict(trajectories=trajectories,metrics=ms,example={k:run(trajectory('место',3),k) for k in m})
    Path('trajectory.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    print(json.dumps(ms,ensure_ascii=False))
if __name__=='__main__': main()
