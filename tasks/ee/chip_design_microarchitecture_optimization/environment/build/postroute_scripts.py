"""Install and verify the fixed ORFS post-route scheduling change."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

SCRIPTS = Path('/OpenROAD-flow-scripts/flow/scripts')
REPLACEMENTS = Path(__file__).resolve().parent.parent / 'physical'
IDENTITY = Path('/opt/task_noc/postroute_identity.json')
ORIGINAL = {'README.md': {'execute': 0,
               'sha256': '2e5e22a594339dabd4261788405fe9ac323cdf357ad6ef95bfa379c7391b1808'},
 'abc_area.script': {'execute': 0,
                     'sha256': '58859a054b67f8334f9d20340657ef950f5acb865719c1ac303fd31f0cac03bf'},
 'abc_retime.script': {'execute': 0,
                       'sha256': '987eb470cd5f83cc8c752cf414b5011880329104594dbf5808345b83b7559904'},
 'abc_speed.script': {'execute': 0,
                      'sha256': 'b9fdf10e71bed1207573261c5496df103d73aaee09d86d327cdfe6afbfa07114'},
 'abc_speed_gia_only.script': {'execute': 0,
                               'sha256': 'f4c4302ee1e02f100238c1c8efd8718ba0b2649508ef0b6683e715ca4d701323'},
 'cdl.tcl': {'execute': 0,
             'sha256': 'c81751cc5bdb760b59656788314c38c6a90c70d13441102fb730ec3cc07545d4'},
 'cts.tcl': {'execute': 0,
             'sha256': '40f7ddd2c24ce60eb17aa440fffaa44407ffc25c01c4df8cc57926ee81460898'},
 'defaults.py': {'execute': 73,
                 'sha256': 'a3040ee6db3331b7bc04933c0cf33a56b1db4dd3843d3d33681ba205cca904ef'},
 'deleteNonClkNets.tcl': {'execute': 0,
                          'sha256': '477c5eb4948862556a37f842291ef937fad19fb762d59abee0fca7501591ea28'},
 'deletePowerNets.tcl': {'execute': 0,
                         'sha256': '8f4126373160c056774bbb4347d1ca654a0567764e092aee3370977c1708e013'},
 'deleteRoutingObstructions.tcl': {'execute': 0,
                                   'sha256': 'a7440564abbe208094d291ec98e6b3c9f169e24b61f3eeddd754338b04d57919'},
 'density_fill.tcl': {'execute': 0,
                      'sha256': '662e85b6dee413e5c3c5633b9d16b92bf1a2191a9e1d4b66a106f31a535d5392'},
 'detail_place.tcl': {'execute': 0,
                      'sha256': '161821c0e864e97fd77be89b47d1a6fda18b9162b8135886d9afe2b5f70df431'},
 'detail_route.tcl': {'execute': 0,
                      'sha256': 'a21fd34d5104533a865f2e138c9fed546416ac6a37b1457baa8c0715537e0ba0'},
 'escape.sh': {'execute': 73,
               'sha256': 'aae36411c58843258783030267f7eedd0d2d49d9a3cbf6930ba70e281b819a4e'},
 'fillcell.tcl': {'execute': 0,
                  'sha256': '272afe7d1362a9e9edd30f3c839407218f4fcfe81c726dc47b9abf1da0989a30'},
 'final_connect.tcl': {'execute': 0,
                       'sha256': 'cc85781e0387a787e2ac32a43db004390c5e62130f69a109b08cdaed836f4580'},
 'final_outputs.tcl': {'execute': 0,
                       'sha256': 'b56f8584f32520191869a7f6da061843b27d1cf574176902c281c7f11a159168'},
 'final_report.tcl': {'execute': 0,
                      'sha256': '93f8cca87ec112990ef7e5334b2eb16c66a2b9c4393958cce23769b8a3d6cd04'},
 'floorplan.tcl': {'execute': 0,
                   'sha256': '9a32edb5aa79ba38320a4e76d312019ee44675677298705d58bc79818084d0ad'},
 'floorplan_to_place.tcl': {'execute': 0,
                            'sha256': '662721482ed6dedc56115ed7ee304d8b567e200e6b30b99ff7d3e110a87d4bb2'},
 'flow.sh': {'execute': 73,
             'sha256': '75a317153c67818f6d7189bfc8ff0a4f489d4baa136e36200b082c3f787bdb1f'},
 'flow.tcl': {'execute': 0,
              'sha256': 'f7e3d557024b46478e0ec47a26b57ae2dabded7236cc0a18dfd3715258676e68'},
 'formal_check.tcl': {'execute': 0,
                      'sha256': '2c4ace8d3a90000f0bd0d22dccab6659c3af28e43b42db3d1a1712fc4d8a89f5'},
 'generate-variables-docs.py': {'execute': 73,
                                'sha256': 'c698368a88645fd08fabdcfc210d5b1253bf68690802e0ec9441bda294998c1e'},
 'generate_abstract.tcl': {'execute': 0,
                           'sha256': '5b40c4f2c5884e5dd77f437916b3667c571853ef22a33425d0234ce17ec76056'},
 'global_place.tcl': {'execute': 0,
                      'sha256': '05a7a124580f8a023113ad1f4d56c15e61c3640142f4581c27d5ebaa6aa59e33'},
 'global_place_skip_io.tcl': {'execute': 0,
                              'sha256': 'd8d7cfeea598ef6f7f3a0e3c575f226f1c6f46c7bc73240b5cc23377d371ff22'},
 'global_route.tcl': {'execute': 0,
                      'sha256': '3968898c9abd8c0fd56c50d08bed6d3943bdc641f63c8674817449bbec2706ce'},
 'io_placement.tcl': {'execute': 0,
                      'sha256': '95c9b5a0901c52a586407b7601c6dd6d4f3f14c0057e99a16da140d3f165517e'},
 'klayout.sh': {'execute': 73,
                'sha256': '0073b8046e4a7a13a03732694e2016b225e2ca4476e911e2b2deabef8b8915c4'},
 'klayout/README.md': {'execute': 0,
                       'sha256': '3dfde8307d3f4ba46c73c7ccf01b8ba2f392f8aabb4da9586c751d989d2ce7ac'},
 'klayout/src/GenericLayerNameMapper.rb': {'execute': 73,
                                           'sha256': '00a7b0ffd44a4ffa41df1235991f2526e80ff4720af4b79dd6e28782f8c5ff94'},
 'klayout/src/KLayoutLayerMapGenerator.rb': {'execute': 73,
                                             'sha256': 'a12948ef97597338e0c56923766e14af7fe85f5f8b4ac3eb67ad56468184863a'},
 'klayout/src/KLayoutLayerPropertiesFileGenerator.rb': {'execute': 73,
                                                        'sha256': '00b4d90d95d1a9758a2d99dc7e1d672c1515f2df5f076d9e7220435f9bfe55f3'},
 'klayout/src/KLayoutTechFileGenerator.rb': {'execute': 73,
                                             'sha256': 'cf6fb9f3f849365aec6df6e40d33f3fa26aed2788e896aa8932bffd9b5b63b22'},
 'klayout/src/LEFLayer.rb': {'execute': 73,
                             'sha256': '439df1f75a25adb072a3a7238d6f39912f53c4eb24be74f633b3642688178004'},
 'klayout/src/LEFNamedObject.rb': {'execute': 73,
                                   'sha256': 'b570921797b6c038867d6f973314aee518c1452fdd3a760b79e9087e84de594b'},
 'klayout/src/LEFVia.rb': {'execute': 73,
                           'sha256': '01f711a4e90eaca3793954230648752ae120895e3df7032ca2e86de5fbe1bd4f'},
 'klayout/src/LEFViaData.rb': {'execute': 73,
                               'sha256': '091009a5b136440bb9a89178cc0444e2b7e542d0bf9057fca1a6d019d72af68b'},
 'klayout/src/gen_klayout_files.sh': {'execute': 73,
                                      'sha256': 'a23c1efb1df71cc96a3a39ce355e6d3bc58b7021e8fed6c24069af29f66d45de'},
 'klayout/test/GenericLayerNameMapperTest.rb': {'execute': 73,
                                                'sha256': '89d180b01e10a291fa2de0c935d69984fcafa40e513675444da567e8d804739c'},
 'klayout/test/KLayoutLayerMapGeneratorTest.rb': {'execute': 73,
                                                  'sha256': 'fc54c8fccc29532f18018853cab20eb04e752645bcd3948109049073287837ef'},
 'klayout/test/LEFLayerTest.rb': {'execute': 73,
                                  'sha256': 'a588cb1a4833b684c488e130dfea39a75124344af573f63f9eac9f5fdf6c0227'},
 'klayout/test/LEFNamedObjectTest.rb': {'execute': 73,
                                        'sha256': '1cd9ae28fa6d464272f15de212ef019964ab859af54c7304977398cfaa334f0a'},
 'klayout/test/LEFViaDataTest.rb': {'execute': 73,
                                    'sha256': 'a0988aa4391cc89e7d19094f0f2de9191a9658b94da6c54b778de8025b0d3dce'},
 'klayout/test/LEFViaTest.rb': {'execute': 73,
                                'sha256': '4edf5897c7ece2402a1ff1efc8decc839753df97ea93e38b0efa7eb289f6ff67'},
 'load.tcl': {'execute': 0,
              'sha256': '415b286834a3dbd3326b70c78e1da5fd4b7d6993096f8d3b141ab8b87ab49f28'},
 'macro_place.tcl': {'execute': 0,
                     'sha256': 'f6cca8e16a76e1d6f72340b4b341e6fb6bf62fe2405f302afc7a97a0eb337262'},
 'macro_place_util.tcl': {'execute': 0,
                          'sha256': '4ac3f736dca63683a1b635a18af326d310ff950093dc013f128a1714bcb57422'},
 'mem_dump.py': {'execute': 0,
                 'sha256': 'b3c62d62268534ce120bd6e408141891d3d526e5e427bb98198d25ad41f4e0d7'},
 'memories/detect.py': {'execute': 0,
                        'sha256': 'dc2017586f3ba9e66f757bc9c31c56ec9849fbbff8a3409357b6ff4afc9b731c'},
 'memories/detect_test.py': {'execute': 0,
                             'sha256': 'd0c621824b32378b6a67eb0ecdb4519357793cd66a05a9260f907c5fe5fc384b'},
 'memories/extract_memories.tcl': {'execute': 0,
                                   'sha256': '80083e82f0e7c1af8e2cab74541b358ea7ed90c607249334debd321225cc7ce5'},
 'memories/gen_memories.py': {'execute': 0,
                              'sha256': '8c59d4ab333f7b824244eb804ef794d134a99d348985f5f4cc86ca9d9f435833'},
 'memories/gen_memories_test.py': {'execute': 0,
                                   'sha256': '56f166d8c3a4d6ed60ed3b5e5c80074e308ea8d8505ff5d0964ae8deb142e7d6'},
 'memories/idiomatic.py': {'execute': 0,
                           'sha256': '555460c319e950fb628e28adce922a3c86c7e636c8cceb50bdbbb8c4705347f0'},
 'memories/idiomatic_test.py': {'execute': 0,
                                'sha256': '6620aaccc2f455d959572dde3b87fbd345c7c16b1987dd752f6e3ef2cc890c50'},
 'memories/schema.py': {'execute': 0,
                        'sha256': '09037094036be0fb2267f4a4f6ba155321edf6fcc4fad4281f5f55a53dddb7bf'},
 'memories/schema_test.py': {'execute': 0,
                             'sha256': '2cd22b5135e7440774d3b376fce913728f81f9d63f9302707d3f9fff401ea0d5'},
 'non_stage_variables.py': {'execute': 73,
                            'sha256': '92b1702f98b010558c199dcf302c1d991b4c334a1910e344bfa5c223b0573f3f'},
 'noop.tcl': {'execute': 0,
              'sha256': '01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b'},
 'open.tcl': {'execute': 0,
              'sha256': '52f67827c6b69c385e378c8da883e022447b6dd3926f4d3b4e5078d9a781e178'},
 'pdn.tcl': {'execute': 0,
             'sha256': 'e074e0b502c2c9224e44d7abcb7a1476b95332a474da9a4219dc2f7657f3c87f'},
 'read_liberty.tcl': {'execute': 0,
                      'sha256': '2d484b96c98e9931a1e800aee5e6b765a5d3d961c7baf40d6079cad5a57c6d2b'},
 'report_metrics.tcl': {'execute': 0,
                        'sha256': 'b314571634205e7f739126bc9e6923f7f65ea510307ed2b92ee4e4a7d890f329'},
 'resize.tcl': {'execute': 0,
                'sha256': '65db769f12cae16b159d3b13fb9172c786bef7edede50314b2392548a872a7f4'},
 'run_command.py': {'execute': 0,
                    'sha256': 'c6e1f733b88c4f59d342fc41e674b955c467c4a16bd454f09cf2db0297f4da97'},
 'save_images.tcl': {'execute': 0,
                     'sha256': '379d6b3da7004b49761695658ab0ef29fe25c09bedc4572b05be6b39608ec973'},
 'synth.sh': {'execute': 73,
              'sha256': 'cde6d985d78e174c3d9804435b9eb5640db7514699352555e37b83c19b611448'},
 'synth.tcl': {'execute': 0,
               'sha256': '86b33cb3d9acb146da0861289f0627886fbf96d0101b2b54eee6470189f87b96'},
 'synth_canonicalize.tcl': {'execute': 0,
                            'sha256': 'd2e1bcfa0bf358117a21db9d5ce75997ef69f4059b25a842ecbb725417a6d18a'},
 'synth_metrics.tcl': {'execute': 0,
                       'sha256': '502e9825a4161eee666f76e73a63dfa8d025541146e84e1f353c112abd428175'},
 'synth_odb.tcl': {'execute': 0,
                   'sha256': '13caa49b68d08d89aaf3ca1eac812365d07f50015b59d3f3d2d1de1aa3caa347'},
 'synth_preamble.tcl': {'execute': 0,
                        'sha256': 'a9d6fd10f66c528b71e5a9c80bf785d205d7861d7f32724b74db489191fc08f2'},
 'synth_stdcells.tcl': {'execute': 0,
                        'sha256': 'c09091218336176217026dda9c7def112b5976f6434bfaf2f347ec970b529e38'},
 'synth_syn.tcl': {'execute': 0,
                   'sha256': 'cd20def8f817e99fdfc3bbf2ae597d24640e690cb081f032923e33e8517832cb'},
 'synth_wrap_operators-booth.v': {'execute': 0,
                                  'sha256': 'f54c5517ad36426128ff8e8fb6d1772077319ce062731a88c968841e30ce5897'},
 'synth_wrap_operators.tcl': {'execute': 0,
                              'sha256': '48db93014182b6fa461f98085fd92e0e542cb0d1f28838bb108347b48f602d46'},
 'tapcell.tcl': {'execute': 0,
                 'sha256': 'f53c2103b653b94feb6f92612c357dc35fb80f2bb5adaa605d5f6a1bfde84f52'},
 'util.tcl': {'execute': 0,
              'sha256': 'fe80658e25a486d054845782a4d9be8e149586ae45e4e2bc7928435189199841'},
 'variables.json': {'execute': 0,
                    'sha256': '2ba3f6b3ed0a669c4899e3b01c321f410b394e3096971bd6ee82a716e15c4856'},
 'variables.mk': {'execute': 0,
                  'sha256': '1e4998dd7c88ad44724b1294eca6f82d481cd6b77b1b3953e31bcd88531d458f'},
 'variables.yaml': {'execute': 0,
                    'sha256': 'b79c85dda002fa9b4bf96e8b63a19bd2c470f14d1e61a8fc0ef5c3fd4182c5f7'},
 'view_cells.tcl': {'execute': 0,
                    'sha256': '92909599ff5b7a61f24ab995043c4beb199d01c8475a4f6950cb4122a2e05886'},
 'write_def.tcl': {'execute': 0,
                   'sha256': '715240a6d0cb7551d0bd703016631e5a63c5a681efa4530a9f152da7df5f622e'},
 'write_ref_sdc.tcl': {'execute': 0,
                       'sha256': 'ffc128b0ff914a6d3782dceb7b665cbe40d80c876df32ce33b04966ddb243a3b'},
 'write_verilog.tcl': {'execute': 0,
                       'sha256': '900ab49b8ae717ae1bfcee1da938ffb121613eea72dd5004ef8a04a7cbc77a50'},
 'yaml_to_json.py': {'execute': 73,
                     'sha256': '102ae2b6371dd6ae1722949304bc61abf7cd7b75439a75b120a809be43244b9c'},
 'yosys_keep.tcl': {'execute': 0,
                    'sha256': 'baffd22be527aba0655b90b3ede49d210710bd87cc38271e3b79db4550045b5c'},
 'yosys_load.tcl': {'execute': 0,
                    'sha256': 'bb9da6d4caefe6fa883bdb302c3b1c715dc457dddf416d42b85210d3b378ab84'}}
PATCHED = {'branches.py': 'fe59291da6da62ee7a37f805563ac556849cbfa3bab838090bedaed947a3da0e',
 'final_outputs.tcl': '839e42a6773c194411451286fd426cce446c4b23ad607b04d69e9d0ccf61b87f',
 'lec.tcl': 'a36d0e9cac7be7ba6d7704ef1eab5a366519cdf8887c42bf91674dc7abeb3808'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    if root.is_symlink():
        raise ValueError('Script root is a symlink')
    result = {}
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Script tree contains a symlink')
        if path.is_file():
            result[str(path.relative_to(root))] = {
                'sha256': sha(path), 'execute': path.stat().st_mode & 0o111}
    return result


def expected():
    result = {name: dict(value) for name, value in ORIGINAL.items()}
    for name, digest in PATCHED.items():
        result[name] = {'sha256': digest, 'execute': ORIGINAL.get(name, {}).get('execute', 0)}
    return result


def verify():
    lock = json.loads((REPLACEMENTS.parent / 'source_lock.json').read_text())
    if lock['orfs']['local_postroute_patch']['files'] != PATCHED:
        raise ValueError('Source lock does not bind the installed post-route patch')
    actual = inventory(SCRIPTS)
    if actual != expected():
        raise ValueError('Installed post-route scripts differ from the fixed closure')
    for name in actual:
        path = SCRIPTS / name
        if path.stat().st_uid != 0 or path.stat().st_mode & 0o222:
            raise ValueError('Installed script must be root-owned and read-only')
    record = json.loads(IDENTITY.read_text())
    if record != {'format': 1, 'files': actual}:
        raise ValueError('Installed post-route manifest differs')
    if IDENTITY.is_symlink() or IDENTITY.stat().st_uid != 0 or IDENTITY.stat().st_mode & 0o222:
        raise ValueError('Post-route manifest must be root-owned and read-only')
    return {'manifest_sha256': sha(IDENTITY), 'files': actual}


def install():
    if inventory(SCRIPTS) != ORIGINAL:
        raise ValueError('Pinned original ORFS scripts differ before installation')
    if IDENTITY.exists() or IDENTITY.is_symlink():
        raise ValueError('Post-route installation must be fresh')
    # Validate every input before modifying any installed script.
    for name, digest in PATCHED.items():
        path = REPLACEMENTS / name
        if path.is_symlink() or sha(path) != digest:
            raise ValueError('Post-route replacement identity differs')
    for name in PATCHED:
        shutil.copyfile(REPLACEMENTS / name, SCRIPTS / name)
    for name, value in expected().items():
        (SCRIPTS / name).chmod(0o444 | value['execute'])
    IDENTITY.write_text(json.dumps({'format': 1, 'files': inventory(SCRIPTS)}, indent=2) + '\n')
    IDENTITY.chmod(0o444)
    return verify()


if __name__ == '__main__':
    if sys.argv[1:] == ['--install']:
        print(json.dumps(install()))
    elif sys.argv[1:] == ['--verify']:
        print(json.dumps(verify()))
    else:
        raise SystemExit('Use --install at image construction or --verify')
