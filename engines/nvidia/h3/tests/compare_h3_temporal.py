"""CPU NumPy oracle for native AV periodic indexing, padding-noise and duration alignment."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('binary');p.add_argument('--output',type=Path);args=p.parse_args()
    data=json.loads(subprocess.check_output([args.binary],text=True))
    def array(key):
        d=data[key];return np.asarray(d['values'],dtype=np.float32).reshape(d['shape'])
    v,a,swap=array('video'),array('audio'),array('swap')
    # np.pad/np.roll are independent of the native per-row memcpy implementation.
    vr=np.roll(v,5,axis=0);sr=np.roll(swap,5,axis=0)
    expected=np.pad(vr,((10,12),(0,0),(0,0),(0,0)),mode='wrap')
    delta=np.pad(sr,((10,12),(0,0),(0,0),(0,0)),mode='wrap');delta[10:25]=0
    expected+=np.float32(.73)*delta
    checks={}
    def check(name,actual,expected,atol=0):
        error=float(np.abs(actual.astype(float)-expected).max());checks[name]={'max_abs_error':error}
        np.testing.assert_allclose(actual,expected,rtol=0,atol=atol)
    check('periodic_video_noise',array('padded'),expected)
    check('rotated_video',array('video_rotated'),vr)
    check('periodic_audio',array('audio_padded'),np.pad(a,((0,0),(56,59),(0,0)),mode='wrap'))
    short=np.pad(v[:5],((15,17),(0,0),(0,0),(0,0)),mode='wrap')
    short_swap=np.pad(swap[:5],((15,17),(0,0),(0,0),(0,0)),mode='wrap');short_swap[15:20]=0
    check('padding_longer_than_video_core',array('short_padded'),short+np.float32(.73)*short_swap)
    check('padding_longer_than_audio_core',array('short_audio_padded'),np.pad(a[:,:28],((0,0),(227,227),(0,0)),mode='wrap'))
    x=np.arange(85)+.5;d=np.abs(x-57);d=np.minimum(d,85-d)
    check('second_view_weight',np.array(data['weights']),d/(d+np.minimum(x,85-x)),1e-7)
    def filter(x,axis):
        shape=[1]*x.ndim;shape[axis]=x.shape[axis]
        position=(np.arange(x.shape[axis],dtype=np.float32)*np.float32(.01)).reshape(shape)
        return x*x*np.float32(.25)+np.roll(x,1,axis=axis)*np.float32(.75)+position
    for views in (1,2):
        for limit in (2,3):
            predictions=[]
            for shift in ([0] if views==1 else [0,1]):
                vr=np.roll(v,shift*5,axis=0);ar=np.roll(a,round(shift*17*40/24),axis=1)
                sr=np.roll(swap,shift*5,axis=0)
                vv=np.empty_like(v);aa=np.empty_like(a)
                for start in range(0,3,limit):
                    count=min(limit,3-start);begin=start*5;end=(start+count)*5
                    vp=np.pad(vr,((5,7),(0,0),(0,0),(0,0)),mode='wrap')[begin:end+12].copy()
                    ns=np.pad(sr,((5,7),(0,0),(0,0),(0,0)),mode='wrap')[begin:end+12].copy();ns[5:5+end-begin]=0
                    vp+=np.float32(.73)*ns
                    a0=round(start*17*40/24);a1=round((start+count)*17*40/24)
                    ap=np.pad(ar,((0,0),(28,36),(0,0)),mode='wrap')[:,a0:a1+64]
                    vv[begin:end]=filter(vp,0)[5:5+end-begin]
                    aa[:,a0:a1]=filter(ap,1)[:,28:28+a1-a0]
                predictions.append((np.roll(vv,-shift*5,axis=0),np.roll(aa,-round(shift*17*40/24),axis=1)))
            ev,ea=predictions[0]
            if views==2:ea=ea+(predictions[1][1]-ea)*np.asarray(data['weights'],dtype=np.float32)[None,:,None]
            key=f'prediction_{views}_{limit}'
            check(key+'_video',array(key+'_video'),ev)
            check(key+'_audio',array(key+'_audio'),ea)
    pcm=array('pcm')[:,800:4800];xp=np.arange(4001);coords=np.arange(3997)*4000/3997
    ref=np.stack([np.interp(coords,xp,np.r_[channel,channel[0]]) for channel in pcm])
    check('periodic_pcm_resample',array('resampled'),ref,2e-7)
    # Independent dense scatter matrix oracle: overlapping windows have equal
    # lengths and straddle zero. Test both channels, audio rounding and rotations.
    overlap_predictions=[]
    for shift in (0,1):
        vv=np.zeros_like(v,dtype=np.float64);aa=np.zeros_like(a,dtype=np.float64)
        vw=np.zeros(15);aw=np.zeros(85)
        for start in (0,1,2):
            vi=(np.arange(22)+start*5-shift*5-5)%15
            src=v[vi].copy();delta=swap[vi].copy();delta[5:15]=0
            src+=np.float32(.73)*delta
            a0=round(start*17*40/24);a1=round((start+2)*17*40/24)
            ai=(np.arange(a1-a0+64)+a0-28-round(shift*17*40/24))%85
            vp=filter(src,0)[5:15];ap=filter(a[:,ai],1)[:,28:28+a1-a0]
            vm=np.eye(15)[(np.arange(10)+start*5)%15].T
            am=np.eye(85)[(np.arange(a1-a0)+a0)%85].T
            wv=np.sin(np.pi*(np.arange(10)+.5)/10)**2
            wa=np.sin(np.pi*(np.arange(a1-a0)+.5)/(a1-a0))**2
            vv+=(vm@(vp.reshape(10,-1)*wv[:,None])).reshape(v.shape)
            aa+=np.einsum('ij,cjd,j->cid',am,ap,wa)
            vw+=vm@wv;aw+=am@wa
        vv/=vw[:,None,None,None];aa/=aw[None,:,None]
        overlap_predictions.append((np.roll(vv,-shift*5,axis=0),np.roll(aa,-round(shift*17*40/24),axis=1)))
    for views in (1,2):
        ev,ea=overlap_predictions[0]
        if views==2:ea=ea+(overlap_predictions[1][1]-ea)*np.asarray(data['weights'])[None,:,None]
        check(f'overlap_{views}_video',array(f'overlap_{views}_video'),ev,3e-7)
        check(f'overlap_{views}_audio',array(f'overlap_{views}_audio'),ea,3e-7)
    for row in data['ring_plans']:
        n,cap,ov=row['clips'],row['capacity'],row['overlap'];windows=row['windows']
        weights=np.zeros(n*5);aw=np.zeros(round(n*17*40/24))
        for start,count in windows:
            assert count==min(n,cap)
            np.add.at(weights,(np.arange(count*5)+start*5)%(n*5),1)
            a0=round(start*17*40/24);a1=round((start+count)*17*40/24)
            np.add.at(aw,np.arange(a0,a1)%len(aw),1)
        assert np.all(weights>0) and np.all(aw>0)
        if n>cap:
            gaps=np.diff([x[0] for x in windows]+[n]);assert max(gaps)<=cap-ov
    checks['ring_plan_coverage']={'cases':len(data['ring_plans']),'status':'passed'}
    for row in data['context_plans']:
        n,context=row['frames'],row['context'];video=np.zeros((n-5)//17*5+2,dtype=int)
        audio=np.zeros(round(n*40/24),dtype=int);prev_end=None
        for start,count in row['windows']:
            assert 5<=count<=row['chunk'] and count%17==5
            v0=start//17*5;vc=(count-5)//17*5+2
            a0=round(start*40/24);a1=round((start+count)*40/24)
            assert a1-a0 in [int(count*40/24),int(np.ceil(count*40/24))]
            if prev_end is not None:
                vp=(context-5)//17*5+2;ap=round((start+context)*40/24)-a0
                assert np.all(video[v0:v0+vp]>0) and np.all(audio[a0:a0+ap]>0)
                assert prev_end==start+context
            video[v0:v0+vc]+=1;audio[a0:a1]+=1;prev_end=start+count
        assert np.all(video>0) and np.all(audio>0) and prev_end==n
    checks['multiple_windows_and_clean_contexts']={'cases':len(data['context_plans']),'windows':[124,158,226,362],'status':'passed'}
    for plan in data['plans']:
        length=plan['frames'];coverage=np.zeros(length,dtype=np.int32);last_end=0
        for i,(start,count) in enumerate(plan['windows']):
            assert start%17==0 and count%17==5 and 5<=count<=124
            assert i==0 or last_end-start==22
            coverage[start:start+count]+=1;last_end=start+count
            assert round((start+count)*40/24)-round(start*40/24)==round(count*40/24)
        assert last_end==length and coverage.min()>=1
    assert data['rejected_invalid_plans']==4
    checks['all_legal_lengths_5_to_719']={'plans':len(data['plans']),'status':'passed'}
    checks['status']='passed'
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
