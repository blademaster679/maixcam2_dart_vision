"""Synthetic fixtures only: no real annotations and no model training."""
from pathlib import Path
import argparse,contextlib,copy,importlib.util,io,json,subprocess,sys,tempfile,threading,unittest,urllib.request
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import kit

def fixture(work):
    work=Path(work);work.mkdir(parents=True);weight=work/'fixture.pt';weight.write_bytes(b'not a real model; no training permitted')
    kit.save(work/'project.json',dict(weights=str(weight),weights_sha256=kit.sha(weight),input_size=320,videos=[],test_fixture=True))
    tasks=[];hashes={};source=[]
    for clip in [31,33,35]:
        for index in range(10):
            ident=f'clip{clip}_f{index:06d}';image=np.random.default_rng(clip*100+index).integers(0,100,(760,1344,3),dtype=np.uint8)
            if index<8:image[340:372,640:672]=[20,245,20]
            relative=f'frames/clip{clip}/{ident}.png';kit.write_image(work/relative,image);hashes[ident]=kit.sha(work/relative)
            tasks.append(dict(id=ident,clip=clip,frame=index,image=relative,width=1344,height=760,split=kit.ROLES[clip],
                exposure_us=2500 if clip in [31,33] else 1000,time_s=index/180,reasons=['SYNTHETIC_TEST_FIXTURE']))
            source.append(dict(id=ident,status='approved',kind='positive' if index<8 else 'negative',origin='human_browser_ui',
                reviewer='SYNTHETIC_TEST_FIXTURE',image_sha256=hashes[ident],
                targets=[dict(bbox=[640,340,672,372],center=[656,356])] if index<8 else [],distractors=[],reviewed_at=0))
    kit.save(work/'tasks.json',tasks);kit.save(work/'frame_hashes.json',hashes);kit.save(work/'reviews.json',{})
    return source

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='green fixture ');self.work=Path(self.tmp.name)/'中文 working directory'
        self.labels=fixture(self.work)
    def tearDown(self):self.tmp.cleanup()
    def approve_fixture(self):kit.save(self.work/'reviews.json',{r['id']:r for r in self.labels})
    def build(self):
        with contextlib.redirect_stdout(io.StringIO()):kit.build(argparse.Namespace(work=self.work,primary_ratio=.8,seed=7))
    def test_training_is_blocked_before_any_review_without_importing_torch(self):
        result=subprocess.run([sys.executable,str(Path(kit.__file__)),'train','--work',str(self.work),'--stage','1','--dry-run'],capture_output=True,text=True)
        self.assertEqual(result.returncode,3);self.assertIn('HUMAN_ACTION_REQUIRED',result.stderr)
        self.assertFalse((self.work/'runs').exists());self.assertFalse((self.work/'DATASET_READY.json').exists())
        self.assertEqual(kit.load(self.work/'HUMAN_ACTION_REQUIRED.json')['pending'],30)
    def test_missing_center_and_nonfinite_geometry_rejected(self):
        task=kit.tasks(self.work)[0];r=copy.deepcopy(self.labels[0]);r['targets'][0]['center']=None
        with self.assertRaises(kit.KitError):kit.validate_review(r,task)
        r=copy.deepcopy(self.labels[0]);r['targets'][0]['center']=[float('nan'),356]
        with self.assertRaises(kit.KitError):kit.validate_review(r,task)
        r=copy.deepcopy(self.labels[0]);r['kind']='negative'
        with self.assertRaises(kit.KitError):kit.validate_review(r,task)
    def test_unknown_is_not_background_and_exclusion_needs_reason(self):
        r=copy.deepcopy(self.labels[0]);r['status']='excluded';r['reason']=''
        with self.assertRaises(kit.KitError):kit.validate_review(r,kit.tasks(self.work)[0])
        r['reason']='uncertain identity';kit.validate_review(r,kit.tasks(self.work)[0])
        self.assertEqual(kit.status_data(self.work)['approved'],0)
    def test_verified_dataset_roundtrip_and_train_dry_run(self):
        self.approve_fixture();self.build();work,p,ready=kit.ready_dataset(self.work)
        self.assertTrue(ready['ready']);self.assertEqual(kit.status_data(work)['state'],'READY_FOR_TRAINING')
        rows=kit.load(work/'dataset/manifest.json');self.assertEqual({r['split'] for r in rows},{'train','val','test'})
        positives=[r for r in rows if r['ground_truth']];self.assertTrue(positives)
        for r in positives:
            values=list(map(float,(work/'dataset'/r['label']).read_text().splitlines()[0].split()));self.assertEqual(len(values),20)
            self.assertEqual(values[8:],[0]*12);self.assertEqual(values[7],2)
            x,y,w,h=r['roi'];sx,sy=r['source_scale'];point=[(values[5]*w+x)/sx,(values[6]*h+y)/sy]
            self.assertAlmostEqual(point[0],656,places=5);self.assertAlmostEqual(point[1],356,places=5)
        for name in ['train','val','test']:
            for line in (work/f'dataset/{name}.txt').read_text().splitlines():self.assertTrue(Path(line).is_file())
        args=argparse.Namespace(work=work,stage=1,name='fixture',device='cpu',batch=2,workers=0,seed=7,dry_run=True)
        with contextlib.redirect_stdout(io.StringIO()) as out:kit.train(args)
        self.assertFalse(json.loads(out.getvalue())['training_started']);self.assertFalse((work/'runs').exists())
    def test_changed_labels_invalidate_training_readiness(self):
        self.approve_fixture();self.build();row=kit.load(self.work/'dataset/manifest.json')[0]
        (self.work/'dataset'/row['label']).write_text('corrupted')
        with self.assertRaises(kit.KitError):kit.ready_dataset(self.work)
    def test_changed_review_invalidates_dataset(self):
        self.approve_fixture();self.build();data=kit.reviews(self.work);data[self.labels[0]['id']]['reviewer']='changed';kit.save(self.work/'reviews.json',data)
        with self.assertRaises(kit.KitError):kit.ready_dataset(self.work)
        self.assertFalse(kit.status_data(self.work)['training_allowed'])
    def test_partial_target_is_not_silently_labeled_background(self):
        target=dict(bbox=[10,10,50,50],center=[30,30]);labels,truth=kit.crop_labels([40,0,64,64],[target],1,1)
        self.assertIsNone(labels);self.assertIsNone(truth)
    def test_cross_split_duplicate_is_rejected_without_publishing_dataset(self):
        source=self.work/'frames/clip31/clip31_f000000.png';target=self.work/'frames/clip33/clip33_f000000.png'
        target.write_bytes(source.read_bytes());digest=kit.sha(target);hashes=kit.load(self.work/'frame_hashes.json')
        hashes['clip33_f000000']=digest;kit.save(self.work/'frame_hashes.json',hashes)
        for r in self.labels:
            if r['id']=='clip33_f000000':r['image_sha256']=digest
        self.approve_fixture()
        with self.assertRaises(kit.KitError):self.build()
        self.assertFalse((self.work/'dataset').exists());self.assertFalse((self.work/'DATASET_READY.json').exists())
    def test_calibration_contains_only_training_rois(self):
        self.approve_fixture();self.build();dest=self.work/'calibration'
        with contextlib.redirect_stdout(io.StringIO()):kit.calibration(argparse.Namespace(work=self.work,count=20,output=dest))
        m=kit.load(dest/'manifest.json');self.assertEqual(m['count'],20);self.assertTrue(all(s.startswith('clip31_') for s in m['images']))
        for image in dest.glob('*.png'):self.assertEqual(kit.read_image(image).shape,(320,320,3))
    def test_http_review_requires_origin_and_session_token(self):
        server=kit.make_server(self.work,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            url=f'http://127.0.0.1:{server.server_port}'
            state=json.load(urllib.request.urlopen(url+'/api/state'));label=copy.deepcopy(self.labels[0]);label['token']=state['token']
            request=urllib.request.Request(url+'/api/review',data=json.dumps(label).encode(),headers={'Content-Type':'application/json'})
            with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(request)
            request.add_header('Origin',url)
            result=json.load(urllib.request.urlopen(request));self.assertEqual(result['pending'],29)
            self.assertEqual(kit.reviews(self.work)[label['id']]['reviewer'],'SYNTHETIC_TEST_FIXTURE')
        finally:server.shutdown();server.server_close();thread.join()

if __name__=='__main__':unittest.main()
