"""Prepare native reference blocks and raw Qwen image/video presentation.

No neural inference runs here. ffmpeg decodes/resamples media; the C++ CLI
encodes every waveform/frame sequence into its actual VAE latents.
"""
import array
import json
import math
import re
import subprocess


def prepare(args, out, tokenizer, request, provenance, sha256):
    from PIL import Image, ImageOps
    entries=[]
    spans=[]
    ids=[]
    tags=[]
    counters=dict(image=0,video=0,audio=0)

    def text(value):
        tokens=tokenizer.encode(value,add_special_tokens=False).ids
        ids.extend(tokens);tags.extend([1]*len(tokens))

    def vision(entry,index,rgb=None,frames=1,timestamp=None):
        ids.append(tokenizer.token_to_id('<|vision_start|>'));tags.append(0)
        gh,gw=entry['height']//16,entry['width']//16
        span=dict(condition_index=index,start=len(ids),grid_h=gh,grid_w=gw,rows=gh*gw//4)
        if rgb is not None:span.update(rgb=str(rgb),height=entry['height'],width=entry['width'],frames=frames,timestamp=timestamp)
        spans.append(span)
        ids.extend([tokenizer.token_to_id('<|image_pad|>')]*span['rows']);tags.extend([0]*span['rows'])
        ids.append(tokenizer.token_to_id('<|vision_end|>'));tags.append(0)

    def canvas(width,height,budget):
        scale=min(1.,math.sqrt(budget/(width*height)))
        return max(32,round(width*scale/32)*32),max(32,round(height*scale/32)*32)

    def pcm(path,index):
        data=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0',
            '-t',str(args.reference_audio_duration),'-ar','32000','-ac','2','-f','f32le','-'])
        samples=array.array('f');samples.frombytes(data)
        if len(samples)%2 or not samples:raise ValueError('Invalid decoded stereo audio')
        # Keep the original stereo order; storage is planar [2,L].
        left=samples[0::2];right=samples[1::2];left.extend(right)
        target=out/f'condition_{index}.pcm.f32';target.write_bytes(left.tobytes())
        return dict(pcm=str(target),samples=len(samples)//2,sample_rate=32000,pcm_sha256=sha256(target))

    def source_record(path,kind,**extra):
        provenance.setdefault('reference_media',[]).append(dict(path=str(path.resolve()),kind=kind,sha256=sha256(path),**extra))

    image_inputs=[('first',args.first_frame),('last',args.last_frame)]+[('reference',p) for p in args.reference]
    for anchor,path in image_inputs:
        if path is None:continue
        image=Image.open(path).convert('RGB');original_size=list(image.size)
        if anchor=='reference':
            width,height=canvas(image.width,image.height,args.reference_max_pixels)
            image=image.resize((width,height),Image.Resampling.LANCZOS)
        else:
            width,height=args.width,args.height
            # Pi-H3's official first frame stretches to the target canvas;
            # the last frame uses a center crop. Keep older recipes intact.
            pi_first = getattr(args,'schedule',None)=='piflow' and anchor=='first'
            image=image.resize((width,height),Image.Resampling.LANCZOS) if pi_first else ImageOps.fit(image,(width,height),Image.Resampling.LANCZOS)
        index=len(entries);raw=out/f'condition_{index}.rgb';raw.write_bytes(image.tobytes())
        entry=dict(anchor=anchor,kind='image',rgb=str(raw),width=width,height=height)
        entries.append(entry);counters['image']+=1
        text(f"<Picture {counters['image']}>: ");vision(entry,index)
        provenance.setdefault('images',[]).append(dict(path=str(path.resolve()),sha256=sha256(path),original_size=original_size,
            prepared_size=[width,height],prepared_rgb_sha256=sha256(raw),resize='Lanczos aspect-preserving resize' if anchor=='reference' else 'Lanczos stretch to canvas' if pi_first else 'Lanczos center crop to canvas'))

    for path in args.reference_video:
        metadata=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)],text=True))
        video=next(s for s in metadata['streams'] if s['codec_type']=='video')
        has_audio=any(s['codec_type']=='audio' for s in metadata['streams']) and not getattr(args,'ic',False)
        width,height=canvas(int(video['width']),int(video['height']),args.reference_video_max_pixels)
        index=len(entries);raw=out/f'condition_{index}.rgb'
        subprocess.run(['ffmpeg','-y','-v','error','-i',str(path),'-vf',f'fps=24,scale={width}:{height}:flags=lanczos',
            '-frames:v',str(args.frames),'-f','rawvideo','-pix_fmt','rgb24',str(raw)],check=True)
        size=raw.stat().st_size;stride=width*height*3
        if size%stride:raise ValueError('Decoded video RGB size mismatch')
        decoded=size//stride
        if getattr(args,'ic',False) and decoded < args.frames:
            if decoded < args.frames-4:
                raise ValueError('IC source shorter than the delivered clip')
            with raw.open('r+b') as stream:
                stream.seek((decoded-1)*stride);last=stream.read(stride);stream.seek(0,2)
                stream.write(last*(args.frames-decoded))
            decoded=args.frames
        if decoded<5:raise ValueError('Reference video must have at least 5 frames at 24fps')
        frames=decoded-(decoded-5)%17
        with raw.open('r+b') as stream:stream.truncate(frames*stride)
        entry=dict(anchor='reference',kind='video_audio' if has_audio else 'video',rgb=str(raw),frames=frames,width=width,height=height)
        if has_audio:
            entry.update(pcm(path,index));counters['audio']+=1;text(f"<Audio {counters['audio']}>: ")
        entries.append(entry);counters['video']+=1;text(f"<Video {counters['video']}>: ")
        indices=list(range(0,frames,12));timestamps=[i/24 for i in indices]
        if len(indices)%2:indices.append(indices[-1]);timestamps.append(timestamps[-1])
        with raw.open('rb') as stream:
            for start in range(0,len(indices),2):
                pair=out/f'vision_{len(spans)}.rgb';data=[]
                for i in indices[start:start+2]:stream.seek(i*stride);data.append(stream.read(stride))
                presentation=entry
                if getattr(args,'ic',False):
                    # IC retains the exact full draft latent; Qwen's preview
                    # budget is independent of the VAE reference geometry.
                    qw,qh=canvas(width,height,262144)
                    data=[Image.frombytes('RGB',(width,height),b).resize((qw,qh),Image.Resampling.LANCZOS).tobytes() for b in data]
                    presentation=dict(entry,width=qw,height=qh)
                pair.write_bytes(b''.join(data));time=sum(timestamps[start:start+2])/2
                text(f'<{time:.1f} seconds>');vision(presentation,index,pair,2,time)
        source_record(path,entry['kind'],original_size=[int(video['width']),int(video['height'])],
            prepared_size=[width,height],decoded_frames=decoded,used_frames=frames,fps=24,
            rgb_sha256=sha256(raw),qwen_frame_indices=indices,qwen_timestamps=timestamps,
            audio_samples=entry.get('samples'),audio_policy=f'original soundtrack, 32kHz stereo, maximum {args.reference_audio_duration} seconds' if has_audio else 'no soundtrack')

    for path in args.reference_audio:
        index=len(entries);entry=dict(anchor='reference',kind='audio',**pcm(path,index));entries.append(entry)
        counters['audio']+=1;text(f"<Audio {counters['audio']}>: ");source_record(path,'audio',samples=entry['samples'],sample_rate=32000)

    if not entries:
        if request.get('window_prompts'):
            request['window_tokens']=[tokenizer.encode(p,add_special_tokens=False).ids for p in request['window_prompts']]
            request['window_text_tags']=[[1]*len(ids) for ids in request['window_tokens']]
        return
    request['visual_conditions']=entries
    # Keep the visual prefix (Picture/Video/Audio presentation) identical for
    # every local prompt. Qwen positions for the visual rows therefore remain
    # stable while the window-local narrative tokens change.
    prefix_ids=list(ids);prefix_tags=list(tags)
    effective=re.sub(r'<Image (\d+)>',r'<Picture \1>',args.prompt.strip());text(effective)
    if len(ids)>4096:raise ValueError('Reference presentation exceeds 4096 tokens; lower reference pixel budgets')
    def positions_for(token_ids, span_list):
        positions=[];cursor=0;i=0;starts={s['start']:s for s in span_list}
        while i<len(token_ids):
            if i in starts:
                s=starts[i];mh,mw=s['grid_h']//2,s['grid_w']//2
                positions.extend([[cursor,cursor+j//mw,cursor+j%mw] for j in range(s['rows'])]);cursor+=max(mh,mw);i+=s['rows']
            else:positions.append([cursor]*3);cursor+=1;i+=1
        return positions
    positions=positions_for(ids,spans)
    request.update(effective_prompt=effective,tokens=ids,text_tags=tags,vision_spans=spans,qwen_positions=positions)
    if request.get('window_prompts'):
        window_tokens=[];window_tags=[];window_positions=[]
        for local in request['window_prompts']:
            token_ids=prefix_ids+tokenizer.encode(local,add_special_tokens=False).ids
            if len(token_ids)>4096:raise ValueError('Window prompt exceeds 4096 tokens')
            window_tokens.append(token_ids);window_tags.append(prefix_tags+[1]*(len(token_ids)-len(prefix_ids)))
            window_positions.append(positions_for(token_ids,spans))
        request.update(window_tokens=window_tokens,window_text_tags=window_tags,window_qwen_positions=window_positions)
    provenance['reference_preprocessing']=dict(video_pixel_budget=args.reference_video_max_pixels,image_pixel_budget=args.reference_max_pixels,
        video_fps=24,qwen_video_fps=2,audio_duration_limit=args.reference_audio_duration,video_frame_policy='truncate to target length then floor to 17n+5; temporal pair repeat-pad for Qwen')
