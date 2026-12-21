"""Synthetic fixtures only: no real annotations and no model training."""
from pathlib import Path
import argparse,contextlib,copy,importlib.util,io,json,subprocess,sys,tempfile,threading,unittest,urllib.request
from unittest.mock import patch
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
    def web_event(self,task,status='target',event_id='event-1',**overrides):
        box=[100.25,200.5,140.75,240.125];center=[120.5,220.25]
        row=dict(event_id=event_id,task_id=task.get('web_task_id',f'c{task["clip"]}_f{task["frame"]:06d}'),
            annotator='SYNTHETIC_WEB_ANNOTATOR',ts_utc='2026-12-17T01:02:03.123Z',status=status,
            targets=[dict(box=box,center=center)] if status=='target' else [],
            distractors=[[10,20,30,40]],exclude_reason='synthetic exclusion' if status=='excluded' else '',
            flag_unsure=False,note='synthetic note',revoked=False,site_source='synthetic-site')
        row.update(overrides);return row
    def write_web_events(self,rows,name='annotations.jsonl'):
        path=self.work/name
        lines=[row if isinstance(row,str) else json.dumps(row,ensure_ascii=False) for row in rows]
        path.write_text(chr(10).join(lines)+chr(10),encoding='utf-8')
        return path
    def import_web(self,path,include_unsure=False):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            kit.import_web(argparse.Namespace(work=self.work,annotations=path,include_unsure=include_unsure))
        return json.loads(output.getvalue())
    def export_web_fixture(self,destination):
        def write_synthetic_jpeg(command,check=True):
            Path(command[-1]).write_bytes(b'\xff\xd8\xff\xd9')
        with patch.object(kit.shutil,'which',return_value='synthetic-ffmpeg'), \
                patch.object(kit.subprocess,'run',side_effect=write_synthetic_jpeg), \
                contextlib.redirect_stdout(io.StringIO()):
            kit.export_web(argparse.Namespace(work=self.work,output=destination))
        return kit.load(destination/'manifest.json')
    def install_explicit_task(self):
        task=copy.deepcopy(kit.tasks(self.work)[0]);old_id=task['id']
        ident='fl1200_d1204_a02_r01_f000536'
        task.update(id=ident,web_task_id=ident,frame=536,exposure_source='flight_camera_config',
            source=dict(date='2026-12-04',aircraft='a02',flight_index=1,run_alias='r01',
                run_key='PRIVATE_RUN_KEY_SHOULD_NOT_LEAK',source_ns=1733270400000000000,time_s=536/180))
        task['source_path']='D:/private/task_sources/PRIVATE_VIDEO_PATH_SHOULD_NOT_LEAK.mp4'
        task['machine_prediction']=dict(box=[901.125,902.25,903.5,904.75],center=[905.125,906.25],score=0.987654)
        hashes=kit.load(self.work/'frame_hashes.json');hashes[ident]=hashes.pop(old_id)
        kit.save(self.work/'frame_hashes.json',hashes);kit.save(self.work/'tasks.json',[task])
        return task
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
    def test_export_web_writes_pending_frames_as_jpeg_with_manifest(self):
        rows=kit.tasks(self.work)[:2];rows[0]['reasons']=['synthetic first reason','synthetic second reason']
        kit.save(self.work/'tasks.json',rows);kit.save(self.work/'reviews.json',{rows[1]['id']:self.labels[1]})
        destination=self.work/'web export'
        result=subprocess.run([sys.executable,str(Path(kit.__file__)),'export-web','--work',str(self.work),
            '--output',str(destination)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,msg=result.stderr)
        manifest=kit.load(destination/'manifest.json')
        self.assertEqual(set(manifest),{'version','created_utc','tasks'});self.assertEqual(manifest['version'],1)
        self.assertRegex(manifest['created_utc'],r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$')
        self.assertEqual(len(manifest['tasks']),1)
        row=manifest['tasks'][0]
        self.assertEqual(row,dict(task_id='c31_f000000',clip=31,frame_index=0,image='images/c31_f000000.jpg',
            width=1344,height=760,exposure_us=2500,reason='synthetic first reason; synthetic second reason'))
        image=destination/row['image'];self.assertTrue(image.read_bytes().startswith(b'\xff\xd8\xff'))
        decoded=kit.read_image(image);        self.assertEqual(tuple(decoded.shape[:2]),(760,1344))

    def test_legacy_web_task_ids_remain_compatible_for_export_and_import(self):
        task=kit.tasks(self.work)[0];kit.save(self.work/'tasks.json',[task])
        manifest=self.export_web_fixture(self.work/'legacy web export')
        self.assertEqual(manifest['tasks'][0]['task_id'],'c31_f000000')
        path=self.write_web_events([self.web_event(task,event_id='legacy-id-event')])
        self.import_web(path)
        review=kit.reviews(self.work)[task['id']]
        self.assertEqual(review['web_task_id'],'c31_f000000')

    def test_export_web_uses_explicit_flight_id_and_only_public_source_metadata(self):
        task=self.install_explicit_task()
        manifest=self.export_web_fixture(self.work/'explicit flight export')
        row=manifest['tasks'][0]
        self.assertEqual(row['task_id'],'fl1200_d1204_a02_r01_f000536')
        self.assertEqual(row['frame_index'],536)
        self.assertEqual(set(row),{'task_id','clip','frame_index','image','width','height','exposure_us','reason',
            'source_date','aircraft','flight_index','run_alias','source_ns','time_s','exposure_source'})
        self.assertEqual({key:row[key] for key in ('source_date','aircraft','flight_index','run_alias','source_ns','time_s',
            'exposure_source')},dict(source_date='2026-12-04',aircraft='a02',flight_index=1,run_alias='r01',
                source_ns=1733270400000000000,time_s=536/180,exposure_source='flight_camera_config'))
        public_json=json.dumps(manifest,ensure_ascii=False)
        for private_value in ('PRIVATE_RUN_KEY_SHOULD_NOT_LEAK','PRIVATE_VIDEO_PATH_SHOULD_NOT_LEAK',
            'machine_prediction','box','center','score','901.125','0.987654'):
            self.assertNotIn(private_value,public_json)

    def test_export_web_rejects_duplicate_ids_missing_images_and_bad_hashes(self):
        task=kit.tasks(self.work)[0];duplicate=copy.deepcopy(task);duplicate['id']=self.labels[1]['id']
        duplicate['image']=task['image'];hashes=kit.load(self.work/'frame_hashes.json')
        hashes[duplicate['id']]=kit.sha(kit.frame_path(self.work,task));kit.save(self.work/'frame_hashes.json',hashes)
        kit.save(self.work/'tasks.json',[task,duplicate])
        destination=self.work/'duplicate export'
        with self.assertRaises(kit.KitError):kit.export_web(argparse.Namespace(work=self.work,output=destination))
        self.assertFalse(destination.exists())
        kit.save(self.work/'tasks.json',[task]);source=kit.frame_path(self.work,task);content=source.read_bytes();source.unlink()
        missing_destination=self.work/'missing export'
        try:
            with self.assertRaises(kit.KitError):
                kit.export_web(argparse.Namespace(work=self.work,output=missing_destination))
        finally:source.write_bytes(content)
        self.assertFalse(missing_destination.exists())
        hashes=kit.load(self.work/'frame_hashes.json');hashes[task['id']]='0'*64;kit.save(self.work/'frame_hashes.json',hashes)
        hash_destination=self.work/'bad hash export'
        with self.assertRaises(kit.KitError):kit.export_web(argparse.Namespace(work=self.work,output=hash_destination))
        self.assertFalse(hash_destination.exists())

    def test_validate_review_accepts_only_human_annotation_origins(self):
        task=kit.tasks(self.work)[0];review=copy.deepcopy(self.labels[0])
        for origin in ['human_browser_ui','human_web_annotation_import']:
            review['origin']=origin;kit.validate_review(review,task)
        review['origin']='automated_prediction'
        with self.assertRaises(kit.KitError):kit.validate_review(review,task)

    def test_imported_reviews_pass_status_and_build(self):
        task_by_id={task['id']:task for task in kit.tasks(self.work)}
        events=[]
        for index,review in enumerate(self.labels):
            task=task_by_id[review['id']]
            status='target' if review['kind']=='positive' else 'no_target'
            event=self.web_event(task,status=status,event_id=f'build-fixture-{index}')
            event['targets']=[dict(box=target['bbox'],center=target['center']) for target in review['targets']]
            event['distractors']=review['distractors']
            events.append(event)
        path=self.write_web_events(events,'build-import.jsonl')
        report=self.import_web(path)
        self.assertEqual(report['imported_approved_count'],30)
        self.assertEqual(kit.status_data(self.work)['state'],'ANNOTATIONS_REVIEWED')
        self.build()
        self.assertTrue((self.work/'dataset/manifest.json').is_file())
        self.assertEqual(kit.status_data(self.work)['state'],'READY_FOR_TRAINING')

    def test_import_web_maps_final_events_and_archives_exact_bytes(self):
        rows=kit.tasks(self.work)
        events=[self.web_event(rows[0],event_id='target-event'),
            self.web_event(rows[1],status='no_target',event_id='no-target-event'),
            self.web_event(rows[2],status='excluded',event_id='excluded-event')]
        path=self.write_web_events(events);raw=path.read_bytes();report=self.import_web(path)
        reviews=kit.reviews(self.work);target=reviews[rows[0]['id']]
        self.assertEqual(target['status'],'approved');self.assertEqual(target['kind'],'positive')
        self.assertEqual(target['targets'],[dict(bbox=[100.25,200.5,140.75,240.125],center=[120.5,220.25])])
        self.assertEqual(target['reviewed_at'],events[0]['ts_utc'])
        self.assertEqual(target['image_sha256'],kit.sha(kit.frame_path(self.work,rows[0])))
        self.assertEqual(target['event_id'],'target-event');self.assertEqual(target['site_source'],'synthetic-site')
        self.assertEqual(target['note'],'synthetic note');self.assertEqual(target['annotations_sha256'],report['annotations_sha256'])
        self.assertEqual(reviews[rows[1]['id']]['kind'],'negative')
        self.assertEqual(reviews[rows[1]['id']]['targets'],[])
        self.assertEqual(reviews[rows[2]['id']]['status'],'excluded')
        self.assertEqual(reviews[rows[2]['id']]['reason'],'synthetic exclusion')
        self.assertEqual((report['approved'],report['excluded'],report['pending']),(2,1,27))
        archive=self.work/'web_imports'/report['annotations_sha256']/'annotations.jsonl'
        self.assertEqual(archive.read_bytes(),raw)
        metadata=kit.load(archive.parent/'metadata.json')
        self.assertEqual(metadata['annotations_sha256'],report['annotations_sha256'])
        self.assertEqual(metadata['event_count'],3);self.assertEqual(metadata['imports'][0]['include_unsure'],False)
        self.assertEqual(len((self.work/'review_history.jsonl').read_text(encoding='utf-8').splitlines()),3)

    def test_import_web_roundtrips_explicit_flight_id_and_local_source_metadata(self):
        task=self.install_explicit_task()
        forged=self.web_event(task,event_id='forged-source-event',
            source=dict(date='2099-01-01',aircraft='fake',run_key='FORGED'))
        forged_path=self.write_web_events([forged],'forged-source.jsonl')
        with self.assertRaisesRegex(kit.KitError,'未知字段：source'):
            self.import_web(forged_path)
        self.assertFalse((self.work/'web_imports').exists())
        client_event_id='c'*128
        event=self.web_event(task,event_id='server-event-id',client_event_id=client_event_id)
        path=self.write_web_events([event],'explicit-flight.jsonl')
        self.import_web(path)
        review=kit.reviews(self.work)[task['id']]
        self.assertEqual(review['id'],'fl1200_d1204_a02_r01_f000536')
        self.assertEqual(review['web_task_id'],'fl1200_d1204_a02_r01_f000536')
        self.assertEqual(review['source'],task['source'])
        self.assertEqual(review['exposure_us'],task['exposure_us'])
        self.assertEqual(review['exposure_source'],task['exposure_source'])
        self.assertEqual(review['event_id'],'server-event-id')
        self.assertEqual(review['client_event_id'],client_event_id)
        history=(self.work/'review_history.jsonl').read_text(encoding='utf-8')
        self.assertIn(client_event_id,history)

    def test_import_web_rejects_invalid_client_event_ids(self):
        tasks=kit.tasks(self.work)[:3]
        events=[self.web_event(tasks[0],event_id='empty-client-id',client_event_id=''),
            self.web_event(tasks[1],event_id='long-client-id',client_event_id='x'*129),
            self.web_event(tasks[2],event_id='control-client-id',client_event_id='bad\\x1fid')]
        path=self.write_web_events(events,'invalid-client-ids.jsonl')
        with self.assertRaises(kit.KitError) as caught:self.import_web(path)
        self.assertIn('client_event_id',str(caught.exception))
        self.assertFalse((self.work/'web_imports').exists())
        self.assertFalse((self.work/'review_history.jsonl').exists())

    def test_import_web_rejects_explicit_flight_id_when_image_hash_changes(self):
        task=self.install_explicit_task()
        hashes=kit.load(self.work/'frame_hashes.json');hashes[task['id']]='0'*64
        kit.save(self.work/'frame_hashes.json',hashes)
        path=self.write_web_events([self.web_event(task,event_id='bad-explicit-hash')],'bad-explicit-hash.jsonl')
        with self.assertRaisesRegex(kit.KitError,'哈希不匹配'):
            self.import_web(path)
        self.assertFalse((self.work/'web_imports').exists())

    def test_import_web_does_not_overwrite_a_local_browser_review(self):
        task=kit.tasks(self.work)[0];local=copy.deepcopy(self.labels[0])
        kit.save(self.work/'reviews.json',{task['id']:local})
        path=self.write_web_events([self.web_event(task,event_id='web-event')])
        report=self.import_web(path);saved=kit.reviews(self.work)[task['id']]
        self.assertEqual(saved,local)
        self.assertEqual(report['preserved_local_review_count'],1)
        history=(self.work/'review_history.jsonl').read_text(encoding='utf-8')
        self.assertIn('web-event',history)

    def test_import_web_latest_event_wins_revocation_restores_pending_and_preserves_local_review(self):
        rows=kit.tasks(self.work);local=copy.deepcopy(self.labels[2])
        kit.save(self.work/'reviews.json',{rows[2]['id']:local})
        first=self.write_web_events([self.web_event(rows[1],event_id='revocable-event')],'first.jsonl')
        self.import_web(first)
        second=self.write_web_events([
            self.web_event(rows[0],event_id='first-choice'),
            self.web_event(rows[0],status='no_target',event_id='latest-choice'),
            self.web_event(rows[1],event_id='revocable-event'),
            self.web_event(rows[1],status='excluded',event_id='revoke-event',
                revoked=True,revokes_event_id='revocable-event')],'second.jsonl')
        report=self.import_web(second);reviews=kit.reviews(self.work)
        self.assertEqual(reviews[rows[0]['id']]['event_id'],'latest-choice')
        self.assertEqual(reviews[rows[0]['id']]['kind'],'negative')
        self.assertNotIn(rows[1]['id'],reviews)
        self.assertEqual(reviews[rows[2]['id']]['origin'],'human_browser_ui')
        self.assertEqual(report['pending'],28)

    def test_import_web_rejects_all_bad_lines_without_writing(self):
        rows=kit.tasks(self.work)
        missing=self.web_event(rows[0],event_id='missing-field');missing.pop('note')
        wrong_type=self.web_event(rows[1],event_id='wrong-type',flag_unsure='false')
        unknown=self.web_event(rows[2],event_id='unknown-task',status='no_target',task_id='c99_f000000')
        duplicate_a=self.web_event(rows[3],event_id='duplicate')
        duplicate_b=self.web_event(rows[4],status='no_target',event_id='duplicate')
        bad_revoke=self.web_event(rows[5],event_id='bad-revoke',revoked=True,revokes_event_id='not-present')
        outside=self.web_event(rows[6],event_id='outside')
        outside['targets'][0]['box']=[10,10,1345,20];outside['targets'][0]['center']=[20,15]
        no_center=self.web_event(rows[7],event_id='no-center');no_center['targets'][0].pop('center')
        bad_time=self.web_event(rows[8],event_id='bad-time',ts_utc='2026-12-17T01:02:03-05:00')
        unknown_field=self.web_event(rows[9],event_id='unknown-field',unexpected=True)
        bad_center=self.web_event(rows[10],event_id='bad-center')
        bad_center['targets'][0]['center']=[50,50]
        bad_numeric=self.web_event(rows[11],event_id='bad-numeric')
        bad_numeric['targets'][0]['center']=['120.5',220]
        nonfinite=json.dumps(self.web_event(rows[12],event_id='nonfinite'),ensure_ascii=False).replace('100.25','NaN')
        original=(self.work/'reviews.json').read_bytes()
        path=self.write_web_events(['{bad json',missing,wrong_type,unknown,duplicate_a,duplicate_b,
            bad_revoke,outside,no_center,bad_time,unknown_field,bad_center,bad_numeric,nonfinite],'invalid.jsonl')
        with self.assertRaises(kit.KitError) as caught:
            self.import_web(path)
        message=str(caught.exception)
        for line_number in range(1,15):self.assertIn(f'第{line_number}行',message)
        self.assertIn('event_id 重复',message);self.assertIn('未知 task_id',message)
        self.assertIn('未知字段：unexpected',message)
        self.assertIn('正面积',message);self.assertIn('center',message)
        self.assertIn('有限数值',message);self.assertIn('非有限 JSON 数值',message)
        self.assertEqual((self.work/'reviews.json').read_bytes(),original)
        self.assertFalse((self.work/'web_imports').exists())
        self.assertFalse((self.work/'review_history.jsonl').exists())

    def test_import_web_rejects_nonprior_cross_task_and_already_revoked_references(self):
        rows=kit.tasks(self.work)
        source=self.web_event(rows[0],event_id='source-event')
        cross_task=self.web_event(rows[1],status='excluded',event_id='cross-task-revoke',
            revoked=True,revokes_event_id='source-event')
        path=self.write_web_events([source,cross_task],'cross-task.jsonl')
        with self.assertRaisesRegex(kit.KitError,'同一 task_id'):self.import_web(path)
        later=self.web_event(rows[0],status='excluded',event_id='early-revoke',revoked=True,revokes_event_id='later-event')
        future=self.web_event(rows[0],event_id='later-event')
        path=self.write_web_events([later,future],'future-reference.jsonl')
        with self.assertRaisesRegex(kit.KitError,'更早的事件'):self.import_web(path)
        revoked=self.web_event(rows[0],event_id='already-revoked')
        first_revoke=self.web_event(rows[0],status='excluded',event_id='first-revoke',
            revoked=True,revokes_event_id='already-revoked')
        second_revoke=self.web_event(rows[0],status='excluded',event_id='invalid-revoke',
            revoked=True,revokes_event_id='already-revoked')
        path=self.write_web_events([revoked,first_revoke,second_revoke],'revoked-reference.jsonl')
        with self.assertRaisesRegex(kit.KitError,'已被撤销'):self.import_web(path)
        self.assertFalse((self.work/'web_imports').exists())

    def test_import_web_partial_files_preserve_unrelated_web_reviews(self):
        rows=kit.tasks(self.work)
        first=self.write_web_events([self.web_event(rows[0],event_id='task-a')],'task-a.jsonl')
        self.import_web(first)
        second=self.write_web_events([self.web_event(rows[1],status='no_target',event_id='task-b')],'task-b.jsonl')
        self.import_web(second)
        saved=kit.reviews(self.work)
        self.assertEqual(saved[rows[0]['id']]['event_id'],'task-a')
        self.assertEqual(saved[rows[1]['id']]['event_id'],'task-b')
        revoke=self.write_web_events([
            self.web_event(rows[1],status='no_target',event_id='task-b'),
            self.web_event(rows[1],status='excluded',event_id='revoke-b',
                revoked=True,revokes_event_id='task-b')],'revoke-b.jsonl')
        self.import_web(revoke)
        saved=kit.reviews(self.work)
        self.assertEqual(saved[rows[0]['id']]['event_id'],'task-a')
        self.assertNotIn(rows[1]['id'],saved)

    def test_import_web_rejects_contract_mismatch_unicode_and_deep_json(self):
        rows=kit.tasks(self.work)
        false_revoke=self.web_event(rows[0],event_id='false-revoke',revokes_event_id='missing')
        true_without_reference=self.web_event(rows[1],event_id='true-without-reference',revoked=True)
        excluded_with_target=self.web_event(rows[2],status='excluded',event_id='excluded-target')
        excluded_with_target['targets']=[dict(box=[1,1,2,2],center=[1.5,1.5])]
        surrogate=json.dumps(self.web_event(rows[3],event_id='unicode'),ensure_ascii=True).replace(
            'synthetic note',r'\ud800')
        deep='['*2000+'0'+']'*2000
        path=self.write_web_events([false_revoke,true_without_reference,excluded_with_target,surrogate,deep],
            'contract-invalid.jsonl')
        with self.assertRaises(kit.KitError) as caught:self.import_web(path)
        message=str(caught.exception)
        for line_number in range(1,6):self.assertIn(f'第{line_number}行',message)
        self.assertIn('revoked=true',message)
        self.assertIn('status=excluded 时 targets 必须为空',message)
        self.assertIn('孤立代理项',message)
        self.assertIn('事件必须是JSON对象',message)
        self.assertFalse((self.work/'web_imports').exists())
        self.assertFalse((self.work/'review_history.jsonl').exists())

    def test_import_web_is_idempotent_for_same_content_and_options(self):
        event=self.web_event(kit.tasks(self.work)[0]);path=self.write_web_events([event])
        first=self.import_web(path);review_bytes=(self.work/'reviews.json').read_bytes()
        history_bytes=(self.work/'review_history.jsonl').read_bytes()
        metadata_bytes=(self.work/'web_imports'/first['annotations_sha256']/'metadata.json').read_bytes()
        second=self.import_web(path)
        self.assertTrue(second['idempotent'])
        self.assertEqual((self.work/'reviews.json').read_bytes(),review_bytes)
        self.assertEqual((self.work/'review_history.jsonl').read_bytes(),history_bytes)
        self.assertEqual((self.work/'web_imports'/first['annotations_sha256']/'metadata.json').read_bytes(),metadata_bytes)
        self.assertEqual(len(history_bytes.splitlines()),1)

    def test_import_web_unsure_defaults_to_excluded_and_can_be_included(self):
        event=self.web_event(kit.tasks(self.work)[0],flag_unsure=True)
        path=self.write_web_events([event]);default_report=self.import_web(path)
        review=kit.reviews(self.work)[event['task_id'].replace('c','clip',1)]
        self.assertEqual(review['status'],'excluded');self.assertIn('拿不准',review['reason'])
        self.assertEqual(review['web_status'],'target')
        self.assertEqual(default_report['web_unsure_count'],1)
        self.assertEqual(default_report['web_unsure_default_excluded'],1)
        summary=kit.status_data(self.work)
        self.assertEqual(summary['web_unsure_count'],1)
        self.assertEqual(summary['web_unsure_default_excluded'],1)
        self.assertEqual(summary['web_unsure_included'],0)
        self.assertEqual((summary['total'],summary['approved'],summary['excluded'],summary['pending']),(30,0,1,29))
        included_report=self.import_web(path,include_unsure=True)
        included=kit.reviews(self.work)['clip31_f000000']
        self.assertEqual(included['status'],'approved');self.assertEqual(included['kind'],'positive')
        self.assertTrue(included['include_unsure'])
        self.assertEqual(included_report['web_unsure_included'],1)
        archive=self.work/'web_imports'/included['annotations_sha256']
        self.assertEqual(len(kit.load(archive/'metadata.json')['imports']),2)
        self.assertEqual(len((self.work/'review_history.jsonl').read_text(encoding='utf-8').splitlines()),2)

    def test_import_web_cli_is_registered_and_dispatches(self):
        event=self.web_event(kit.tasks(self.work)[0],status='no_target',event_id='cli-event')
        path=self.write_web_events([event],'cli.jsonl')
        result=subprocess.run([sys.executable,str(Path(kit.__file__)),'import-web','--annotations',str(path),
            '--work',str(self.work)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,msg=result.stderr)
        report=json.loads(result.stdout);self.assertEqual(report['event_count'],1)
        self.assertEqual(kit.reviews(self.work)['clip31_f000000']['origin'],'human_web_annotation_import')

    def test_extract_uses_ffmpeg_fps_mode_passthrough(self):
        task=kit.tasks(self.work)[0];source=kit.frame_path(self.work,task);content=source.read_bytes()
        source.unlink();kit.save(self.work/'tasks.json',[task]);kit.save(self.work/'frame_hashes.json',{})
        video=self.work/'synthetic source.bin';video.write_bytes(b'synthetic test input, not a video')
        project=kit.load(self.work/'project.json')
        project['videos']=[dict(clip=task['clip'],path=str(video),sha256=kit.sha(video))]
        kit.save(self.work/'project.json',project)
        def fake_ffmpeg(command,check):
            pattern=Path(command[-1]);(pattern.parent/'000001.png').write_bytes(content)
        with patch('kit.shutil.which',return_value='ffmpeg'),patch('kit.subprocess.run',side_effect=fake_ffmpeg) as run:
            with contextlib.redirect_stdout(io.StringIO()):kit.extract(argparse.Namespace(work=self.work))
        command=run.call_args.args[0]
        self.assertIn(['-fps_mode','passthrough'],[command[index:index+2] for index in range(len(command)-1)])
        self.assertNotIn('-vsync',command)
        select_filter=command[command.index('-vf')+1]
        self.assertFalse(select_filter.startswith("select='"))
        self.assertIn(r'eq(n\,',select_filter)
        self.assertNotIn('eq(n,',select_filter)
        self.assertEqual(select_filter,f'select=eq(n\\,{task["frame"]})')
        self.assertTrue(source.is_file());self.assertEqual(kit.sha(source),kit.load(self.work/'frame_hashes.json')[task['id']])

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
