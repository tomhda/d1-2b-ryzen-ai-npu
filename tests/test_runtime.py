import json,pathlib,tempfile,unittest
from unittest.mock import patch
from d1npu2.questions import validate_questions,format_answer
from d1npu2.sessions import vision_fingerprint,complete_context,runtime_paths

class RuntimeTests(unittest.TestCase):
    @patch.dict('os.environ', {'RYZEN_AI_DIR': ''})
    def test_default_deployments_and_cache_separation(self):
        old,old_cache=runtime_paths('1.27.0')
        new,new_cache=runtime_paths('1.30.0')
        self.assertEqual(old,pathlib.Path('C:/Program Files/RyzenAI/1.8.0/deployment').resolve())
        self.assertEqual(new,(pathlib.Path.home()/'RyzenAI/1.9.0/deployment').resolve())
        self.assertEqual(old_cache.name,'d1npu2')
        self.assertEqual(new_cache,old_cache/'ryzen-ai-1.9.0')

    def test_custom_deployment_and_cache_root(self):
        with tempfile.TemporaryDirectory() as directory:
            base=pathlib.Path(directory).resolve()
            cache=base/'cache'
            with patch.dict('os.environ', {'RYZEN_AI_DIR': str(base/'sdk')}):
                self.assertEqual(runtime_paths('1.27.0',cache_dir=cache),
                                 (base/'sdk/deployment',cache))
                self.assertEqual(runtime_paths('1.30.0',base/'other/deployment',cache),
                                 (base/'other/deployment',cache/'ryzen-ai-1.9.0'))
            self.assertFalse(cache.exists())

    def test_mismatched_deployment_and_unknown_runtime(self):
        for version,folder in [('1.27.0','1.9.0'),('1.30.0','1.8.0')]:
            with self.assertRaisesRegex(ValueError,'requires'):
                runtime_paths(version,pathlib.Path('sdk')/folder/'deployment')
        with self.assertRaisesRegex(RuntimeError,'ONNX Runtime'):
            runtime_paths('1.28.0')

    def test_question_validation_and_threshold(self):
        q=validate_questions({'q':{'type':'noul','instructions':'Is it visible?','threshold':.7,'invert':True}})['q']
        result=format_answer('noul',['yes','no'],[.2,.8],q['threshold'],q['invert'])
        self.assertEqual(result,{'type':'noul','noul':.8,'decision':True})
        with self.assertRaises(ValueError):validate_questions({'q':{'type':'text','instructions':'Extract text'}})

    def test_choice_and_score_match_checkpoint_answer(self):
        self.assertEqual(format_answer('choice',['a','b'],[.3,.7]),{'type':'choice','choice':'b','confidence':.7,'probabilities':{'a':.3,'b':.7}})
        result=format_answer('score',['0','1','2'],[.3,.15,.55],legend=['low','mid','high'])
        self.assertEqual(result,{'type':'score','score':2.0,'confidence':.55,'probabilities':{'0':.3,'1':.15,'2':.55},'legend':{'0':'low','1':'mid','2':'high'}})
        self.assertEqual(format_answer('score',['0','1','2'],[.2,.3,.5])['score'],1.0)

    def test_same_size_and_mtime_cannot_hide_external_weight_change(self):
        import hashlib, os
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);(root/'vision').mkdir();model=root/'vision'/'vision_encoder_npu.onnx';model.write_bytes(b'graph')
            data=model.with_name('vision_encoder_npu.onnx_data');data.write_bytes(b'weights')
            (root/'model-manifest.json').write_text(json.dumps({'files':[{'path':'vision/vision_encoder_npu.onnx_data','bytes':7,'sha256':hashlib.sha256(b'weights').hexdigest()}]}))
            first=vision_fingerprint(model);data.write_bytes(b'changed')
            os.utime(data,ns=(data.stat().st_atime_ns,first['weights_mtime_ns']))
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                vision_fingerprint(model)

    def test_incomplete_context_never_gets_completion_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);(root/'ep').mkdir();(root/'ep'/'vision.onnx').write_bytes(b'graph')
            with self.assertRaises(RuntimeError):complete_context(root,{})
            self.assertFalse((root/'complete.json').exists())

    def test_missing_image_is_rejected_before_native_model_load(self):
        from d1npu2.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root=pathlib.Path(directory);questions=root/'questions.json'
            questions.write_text(json.dumps({'q':{'type':'noul','instructions':'Is it visible?'}}))
            with patch('d1npu2.engine.D1') as constructor:
                with self.assertRaises(FileNotFoundError):main(['decide','--model','unused','--questions',str(questions),'--image',str(root/'missing.png')])
                constructor.assert_not_called()

if __name__=='__main__':unittest.main()
