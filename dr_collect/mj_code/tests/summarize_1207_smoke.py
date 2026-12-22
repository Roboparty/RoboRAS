"""Build the five-row three-camera contact sheet from verified exported episodes."""
import argparse
import io
import json
from collections import Counter
from pathlib import Path

import h5py
from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(path.read_bytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('evidence', type=Path)
    args = ap.parse_args()
    root = args.out
    audit = read(root / 'AUDIT_1207QIMAI.json')
    assert not audit['errors'] and audit['splits'] == dict(train=10, evaluation=10, validation=4)
    groups = dict.fromkeys(('TRAIN / DR3D', 'TRAIN / LIGHTS OFF', 'TRAIN / LIGHTS ON',
                            'EVALUATION / UNSEEN', 'VALIDATION / SEEN'))
    replay = []
    for split in ('train', 'eval', 'val'):
        for row in read(root / (split + '_manifest.json'))['records']:
            case = root / 'attempts' / Path(row['relative']).name / 'case'
            meta = read(case / 'episode/meta.json')
            assert meta['replay_steps_checked'] == meta['physics_steps'] > 0 and meta['replay_max_q_err'] <= 1.e-5
            replay.append((meta['replay_steps_checked'], meta['replay_max_q_err']))
            mode = read(case / 'domain_randomization.json')['plan']['lighting']['appearance_mode']
            if split == 'train':
                name = {'dr3d':'TRAIN / DR3D','lights_off_1204':'TRAIN / LIGHTS OFF','lights_on_1204':'TRAIN / LIGHTS ON'}[mode]
            else:
                assert row['asset_split'] == ('unseen' if split == 'eval' else 'seen')
                name = 'EVALUATION / UNSEEN' if split == 'eval' else 'VALIDATION / SEEN'
            if groups[name] is None:
                groups[name] = row
    args.evidence.mkdir(exist_ok=True, parents=True)
    image = Image.new('RGB', (1024, 1500), '#f5f6f5')
    d = ImageDraw.Draw(image)
    fonts = Path('/usr/share/fonts/truetype/dejavu')
    font = lambda size, bold=False: ImageFont.truetype(str(fonts / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
    d.text((24,12),'Piper  /  Three-camera readback',font=font(29,True),fill='#17262b')
    d.text((25,56),'5090-15    /    24 episodes    /    W = 2    /    aligned frames, original RGB',font=font(15),fill='#40595b')
    cams = ('head_camera','left_camera','right_camera')
    for j, label in enumerate(('HEAD','LEFT WRIST','RIGHT WRIST')):
        d.text((24 + 328*j,90),label,font=font(15,True),fill='#334f56')
    selection = []
    for i,(label,row) in enumerate(groups.items()):
        y = 117 + i*276
        d.text((24,y),label,font=font(16,True),fill='#16464d')
        frame = row['actions']//3
        detail = f"seed {row['seed']}   /   frame {frame}   /   {row['actions']} actions"
        d.text((997,y+1),detail,anchor='ra',font=font(14),fill='#53636a')
        with h5py.File(root / row['relative'] / 'episode.hdf5','r') as f:
            for j,cam in enumerate(cams):
                with Image.open(io.BytesIO(bytes(f[f'observation/{cam}/rgb'][frame]))) as src:
                    assert src.size == (320,240), src.size
                    image.paste(src.convert('RGB'),(24+328*j,y+25))
        selection.append(dict(group=label,relative=row['relative'],seed=row['seed'],frame=frame))
    image.save(args.evidence / 'smoke_24ep_1207qimai_contact.png')
    reasons = Counter()
    for reason,n in audit['rejection_reasons'].items():
        try:
            keys = json.loads(reason)['failed_checks']
        except (ValueError,TypeError,KeyError):
            keys = [reason]
        reasons[' + '.join(keys)] += n
    result = dict(splits=audit['splits'],light_modes=audit['light_modes'],total_attempts=audit['total_attempts'],
                  accepted=audit['accepted'],rejected=audit['rejected'],attempt_pass_rate=audit['attempt_pass_rate'],
                  rejection_check_groups=reasons, render=read(root/'render/render_result.json'),
                  replay=dict(episodes=len(replay),all_ticks=sum(x for x,y in replay),max_q_err=max(y for x,y in replay)),
                  selected_frames=selection)
    (args.evidence/'smoke_summary.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
