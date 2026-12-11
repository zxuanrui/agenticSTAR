#!/usr/bin/env python3
"""Convert EgoPortal SBS RGB + paired left-eye reference masks to capture/v1.
Requires ffprobe, NumPy, OpenCV and SciPy. No model inference. Supply a fresh
output directory. Frame names encode zero-based RGB metainfo frame_index.
"""
import argparse
import csv
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def rigid(q,t):
    M=np.eye(4); M[:3,:3]=Rotation.from_quat(q).as_matrix(); M[:3,3]=t
    return M


def nearest(ts, other):
    check(len(other) and np.all(np.diff(other)>0),'invalid sensor timestamps')
    j=np.searchsorted(other,ts).clip(0,len(other)-1); k=(j-1).clip(0)
    j=np.where(abs(other[k]-ts)<=abs(other[j]-ts),k,j); dt=other[j]-ts
    return j,dict(samples=len(other),exact=int(sum(dt==0)),max_abs_ns=int(max(abs(dt))),median_abs_ns=float(np.median(abs(dt))),min_signed_ns=int(min(dt)),max_signed_ns=int(max(dt)))


def thumb(im):
    return cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(160,100),interpolation=cv2.INTER_AREA)


def run(raw,out,refs,segment,width,hfov,max_pose_ms):
    cv2.setNumThreads(2)
    seg=raw/segment; video=seg/'rgb.mp4'
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=pts,dts:stream=width,height,time_base,codec_name','-of','json',str(video)]))
    stream=probe['streams'][0]; rgb=rows(seg/'rgb_metainfo.csv'); n=len(rgb)
    check(load(seg/'segment_manifest.json')['streams']['rgb']['sample_count']==n and n>=2,'RGB count mismatch')
    check([int(r['frame_index']) for r in rgb]==list(range(n)),'nonconsecutive frame_index')
    check([int(r['pts_us']) for r in rgb]==[int(p['pts'])*Fraction(stream['time_base'])*1000000 for p in probe['packets']] and all(p['pts']==p['dts'] for p in probe['packets']),'unsupported reordered video or CSV/packet PTS mismatch')
    ts=np.array([int(r['mid_exposure_utc_ns']) for r in rgb]); check(np.all(np.diff(ts)>0),'nonmonotonic RGB clock')
    cams={c['eye']:c for c in load(raw/'camera_params_rgb.json')['cameras']}; left=cams['left']; w,h=left['width'],left['height']; check((2*w,h)==(stream['width'],stream['height']),'not SBS per-eye grid')
    a=left['intrinsics']; K=np.array([[a['focalX'],0,a['centerX']],[0,a['focalY'],a['centerY']],[0,0,1.]])
    d=np.array(a['radialDistortion']); check(len(d)>=4 and not np.any(d[4:]),'unsupported radial coefficients'); D=d[:4]
    E=rigid(left['extrinsics']['rotation'],left['extrinsics']['position'])
    size=(width,round(width*h/w)); f=width/2/np.tan(np.deg2rad(hfov/2)); P=np.array([[f,0,(size[0]-1)/2],[0,f,(size[1]-1)/2],[0,0,1.]])
    images=sorted(x for x in (refs/'frames').iterdir() if x.suffix.lower() in ['.png','.jpg','.jpeg']); check(images,'no reference frames')
    rh,rw=cv2.imread(str(images[0])).shape[:2]; check(rw*h==rh*w,'reference aspect ratio differs')
    kref=K.copy(); kref[:2,:2]*=rw/w; kref[:2,2]=(K[:2,2]+.5)*rw/w-.5
    maps=cv2.fisheye.initUndistortRectifyMap(kref,D,np.eye(3),P,size,cv2.CV_16SC2)
    heads=rows(seg/'head_pose.csv'); ht=np.array([int(r['timestamp_ns']) for r in heads]); hi,stats=nearest(ts,ht); sync={'head_pose':stats}
    check(stats['max_abs_ns']<=max_pose_ms*1e6,'nearest pose exceeds tolerance')
    c2w=np.stack([rigid([float(heads[j]['quat_'+k]) for k in 'xyzw'],[float(heads[j]['pos_'+k]) for k in 'xyz'])@E for j in hi]).astype('f')
    for fn,col in [('hand_tracking','timestamp'),('tracking_metainfo','mid_exposure_utc_ns'),('ctrl_metainfo','mid_exposure_utc_ns')]:
        if (seg/(fn+'.csv')).exists(): sync[fn]=nearest(ts,np.array([int(r[col]) for r in rows(seg/(fn+'.csv'))]))[1]
    dense,cap=out/'rgb_left',out/'capture'; check(not cap.exists() and not dense.exists(),'choose fresh output')
    for p in [dense/'frames',dense/'tracking',cap/'frames',cap/'mask_object',cap/'tracking']: p.mkdir(parents=True)
    dec=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,4]); check(dec.isOpened(),'cannot decode RGB'); library=[]
    for i in range(n):
        ok,stereo=dec.read(); check(ok,f'cannot decode frame {i}'); eye=cv2.resize(stereo[:,:w],(rw,rh),interpolation=cv2.INTER_AREA); library.append(thumb(eye))
        rect=cv2.remap(eye,*maps,cv2.INTER_LINEAR); check(cv2.imwrite(str(dense/'frames'/f'{i:06}.jpg'),rect,[cv2.IMWRITE_JPEG_QUALITY,95]),'JPEG write failed')
    check(not dec.read()[0],'extra video frames'); dec.release(); library=np.stack(library).astype('int16'); matches=[]
    for ref in images:
        image=cv2.imread(str(ref)); mask=cv2.imread(str(refs/'mask_object'/(ref.stem+'.png')),0)
        check(image.shape[:2]==(rh,rw) and mask is not None and mask.shape==(rh,rw),f'bad reference size: {ref}'); check(mask.any() and np.all(np.isin(mask,[0,1,255])),f'not a binary/nonempty mask: {ref}')
        errors=np.abs(library-thumb(image)).mean((1,2)); i,j=map(int,np.argsort(errors)[:2]); check(errors[i]<3 and errors[j]>errors[i]+.015,f'ambiguous/bad match {ref}: {i}/{j}, {errors[i]}/{errors[j]}')
        mask=cv2.remap((mask>0).astype('uint8')*255,*maps,cv2.INTER_NEAREST); check(mask.any(),f'mask outside pinhole FOV: {ref}')
        check(cv2.imwrite(str(cap/'mask_object'/f'{i:06}.png'),mask),'mask write failed'); os.link(dense/'frames'/f'{i:06}.jpg',cap/'frames'/f'{i:06}.jpg')
        matches.append(dict(reference=ref.name,rgb_index=i,thumbnail_mae=float(errors[i]),runner_up_rgb_index=j,runner_up_mae=float(errors[j]),mask_pixels=int(np.count_nonzero(mask))))
    matches.sort(key=lambda m:m['rgb_index']); ids=[m['rgb_index'] for m in matches]
    for root,inds in [(dense,list(range(n))),(cap,ids)]:
        save(root/'tracking/keyframes.json',[dict(view=v,frame_index=i,frame_name=f'{i:06}.jpg',time_s=(int(ts[i])-int(ts[0]))/1e9) for v,i in enumerate(inds)])
        np.savez_compressed(root/'tracking/cameras.npz',c2w=c2w[inds],intrinsics=np.repeat(P[None].astype('f'),len(inds),axis=0),size=np.array(size,'i'))
    save(cap/'capture.json',dict(format='capture/v1',dataset='egoportal',source=dict(producer='tools/egoportal_to_capture.py',recording=raw.name,segment=segment,object_mask_references=str(refs),calibration_status='provisional; see ../conversion.json'),downscale=1.,undistorted=True,depth='none',image_size=size,frames=[f'{i:06}.jpg' for i in ids],ref_frame=f'{ids[0]:06}.jpg'))
    with (dense/'frame_map.csv').open('w',newline='') as fp:
        writer=csv.writer(fp);writer.writerow(['frame_name','frame_index','frame_id','pts_us','mid_exposure_utc_ns','head_row_0based','head_timestamp_ns','head_minus_rgb_ns'])
        for i,r in enumerate(rgb): writer.writerow([f'{i:06}.jpg',i,r['frame_id'],r['pts_us'],ts[i],hi[i],ht[hi[i]],ht[hi[i]]-ts[i]])
    save(out/'frame_map.json',matches)
    save(out/'conversion.json',dict(recording=raw.name,segment=segment,source_video=stream,decoded_rgb_frames=n,duration_first_to_last_s=float(ts[-1]-ts[0])/1e9,packet_pts_match_csv=True,sync=sync,raw_K=K.tolist(),fisheye_coefficients=D.tolist(),output_K=P.tolist(),output_size=size,hfov_deg=hfov,T_head_from_left_opencv=E.tolist(),stereo_baseline_m=float(np.linalg.norm(E[:3,3]-np.array(cams['right']['extrinsics']['position']))),assumptions=['First SBS half is left; four nonzero radial terms interpreted as OpenCV fisheye. Not a manufacturer-certified model.', 'Head pose assumed world_from_head, position in metres; RGB extrinsic assumed head_from_OpenCV_camera, translation in metres, quaternion xyzw. No board-based calibration, accuracy bound or independent world alignment.', 'Monocular undistortion; no stereo depth, rolling shutter or hardware latency correction. Timestamp equality does not establish physical latency.', 'Object masks come from external paired references (method/annotator unknown), nearest-neighbor warped, not sensor measurements. No pixel hand masks.']))
    print(f'{n} synchronized frames; {len(ids)} verified views: {cap}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);p.add_argument('--references',type=Path,required=True);p.add_argument('--segment',default='segment_000');p.add_argument('--width',default=960,type=int);p.add_argument('--hfov',default=125.,type=float);p.add_argument('--max-pose-ms',type=float,default=10.)
    a=p.parse_args();check(a.width>0 and 0<a.hfov<180 and a.max_pose_ms>=0,'invalid options');run(a.raw,a.out,a.references,a.segment,a.width,a.hfov,a.max_pose_ms)
