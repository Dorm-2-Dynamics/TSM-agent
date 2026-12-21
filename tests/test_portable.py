import json
from zipfile import ZipFile

import av
from PIL import Image
import pytest

from core import config
from tools import pack_flows


def sample(key):
    move = dict(id='M1', name='Move', description='V1 moves', stages=[],
                segments=[dict(start=0,end=1,video_id=key)])
    return dict(videos=[dict(id=key,name='Demo.mp4',duration=1,width=128,height=96)],
                tasks=[dict(id='T1',name='Move objects',description='Move the object.',video_ids=[key],
                            stages=[dict(id='S1',name='Move objects',goal='Lift the object.',modes=[move])])])


def test_disjoint_tasks_only():
    with pytest.raises(ValueError,match='duplicate videos'):
        pack_flows.combine([sample('a'),sample('a')])
    combined=pack_flows.combine([sample('a'),sample('b')])
    modes=[t['stages'][0]['modes'][0] for t in combined['tasks']]
    assert [(m['id'],m['description']) for m in modes]==[('T1M1','V1 moves'),('T2M1','V2 moves')]


def test_bundle_has_media_and_frames_without_local_paths(tmp_path,monkeypatch):
    src=tmp_path/'input.mp4'
    with av.open(str(src),'w') as f:
        stream=f.add_stream('libx264',rate=4)
        stream.width,stream.height,stream.pix_fmt=128,96,'yuv420p'
        for i in range(4):
            f.mux(stream.encode(av.VideoFrame.from_image(Image.new('RGB',(128,96),(0,50*i,0)))))
        f.mux(stream.encode())
    monkeypatch.setattr(pack_flows,'lookup',lambda key:({},src))
    monkeypatch.setattr(config,'DATA',tmp_path)
    target=tmp_path/'demo.zip'
    pack_flows.pack([sample('a')],target,'sample')
    with ZipFile(target) as z:
        page=z.read('flow.html').decode()
        payload=json.loads(page.split('<script type="application/json" id="dataset">')[1].split('</script>')[0])
        assert payload['portable'] and payload['sources']==['media/V01.mp4']
        assert 'input.mp4' not in page and not payload['segments'][0]['clip']
        assert z.read(payload['sources'][0])==src.read_bytes()
        assert z.read(payload['segments'][0]['first']) != z.read(payload['segments'][0]['last'])
        assert z.testzip() is None
    with pytest.raises(ValueError,match='zip'):
        pack_flows.pack([sample('a')],target,'sample')
