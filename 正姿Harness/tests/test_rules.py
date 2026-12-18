"""知识表、读数、场景核对、报告检查和隐私。不需要密钥、不联网、不载入模型权重。"""
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image

from posture_harness_path import ROOT  # noqa: F401  先把项目目录加入搜索路径
from posture_harness import consent, engine, images, knowledge, measures, session as session_module, tools

REAL_REQUIRE = consent.require   # 在 helpers 替换它之前保存
from posture_harness import advice
import helpers
from helpers import FakeEngine, config, do, empty, photo, prepare, read, session

LOWER_LEFT = {'C5': (250, 150)}   # 本人左肩（画面右侧）低 20 像素，约 11°


class Knowledge(unittest.TestCase):
    def test_tables_are_complete(self):
        P = engine.Engine(config()).posture; info = knowledge.table('measures'); scenes = knowledge.table('scenes'); parts = knowledge.table('points')['parts']
        from posture_harness import extra; self.assertEqual(set(info), set(P.NAMES) | set(extra.POINTS))
        ids = [i for p in parts.values() for i in p['ids']]; self.assertEqual((len(ids), set(ids)), (69, set(P._IDS)))
        self.assertEqual(set(scenes['scenes']), {f'{a}.{b}' for a in scenes['postures'] for b in scenes['views']})
        for key in scenes['scenes']:
            posture, view = key.split('.')
            for facing in ('image_left', 'image_right', 'camera'):
                plan = measures.plan({'posture': posture, 'view': view, 'facing': facing})
                self.assertFalse(set(plan['primary'] + plan['optional'] + plan['experimental']) - set(info), key)
        for p in parts.values():
            self.assertFalse(set(p['causes']) - set(knowledge.table('causes')))
        names = {measures.one_side(n) for n in info} | set(info)
        for key, a in knowledge.table('advice').items():
            self.assertFalse(set(a['postures']) - set(scenes['postures']), key); self.assertTrue(a.get('when') or a.get('see') or a.get('general'), key)
            self.assertTrue(all(w['measure'] in names and w['is'] in ('forward', 'backward', 'above', 'below', 'difference') for w in a.get('when', [])), key)
            self.assertTrue(a['do'] and ('source' not in a or a['source']['url'].startswith('https://')), key)
        for posture in advice.ACTIVE:
            self.assertTrue(any(posture in a['postures'] and a.get('general') for a in knowledge.table('advice').values()), posture)
        c, e = knowledge.table('checkup'), knowledge.table('exercises')
        for key, item in c['items'].items():
            self.assertTrue(item['part'] in c['parts'] and item['measure'].replace('_near', '_left') in info and item['ok'] and (len(item['grades']) == 3 if item['mode'] == 'zero' else 'min' in item), key)
            for o in item['outcomes'].values():
                self.assertTrue(o['says'] and o['fix'] and o['often'] and not set(o['train']) - set(e) and (o['train'] or item['part'] == '五官'), key)
        self.assertTrue({x for i in c['look'].values() for x in i['train']} | set(c['base']) <= set(e)); self.assertTrue(all(x['do'] and x['dose'] and x['days'] and x['works'] for x in e.values()))
        for key, table in scenes['targets'].items():
            self.assertTrue(key in scenes['scenes'] and all(t['low'] < t['high'] and t['source'] for t in table.values()))
        self.assertEqual(knowledge.point_name('C11'), '左髋')
        self.assertIn('error', knowledge.lookup('没有的词条xyz')); self.assertIn('hips', knowledge.lookup('髋')['matches']['parts'])


class Measures(unittest.TestCase):
    def one(self, name, points=None, scene=None, **kw):
        return prepare(session(points=points, **kw), measures=[name], **(scene or {}))[0]

    def test_side_words_follow_the_person_in_every_view(self):
        m = self.one('shoulder_line', LOWER_LEFT)
        self.assertEqual((m['status'], m['direction']), ('clear_difference', '本人左侧较低')); self.assertAlmostEqual(m['value'], 11.31, 1)
        self.assertEqual(self.one('shoulder_line', LOWER_LEFT, {'mirrored': True})['direction'], '本人右侧较低')
        back = {a: (400 - x, y) for a, (x, y) in {'C5': (250, 150), 'C6': (150, 130), 'C11': (228, 260), 'C12': (172, 260)}.items()}   # 背面：左肩在画面左边
        self.assertEqual(self.one('shoulder_line', back, {'view': 'back', 'facing': 'away'})['direction'], '本人左侧较低')

    def test_relative_line_offset_and_tilt_signs(self):
        self.assertEqual(self.one('shoulder_vs_hip_line', LOWER_LEFT)['direction'], '以髋线为准，本人左侧较低')
        shifted = {'C5': (270, 130), 'C6': (170, 130)}   # 上身整体移向画面右侧，即本人左侧
        self.assertEqual(self.one('trunk_shift', shifted)['direction'], '偏向本人左侧')
        self.assertEqual(self.one('trunk_axis', shifted)['direction'], '上端偏向本人左侧')
        self.assertEqual(self.one('head_offset', {'C1': (240, 70), 'C2': (220, 70)})['direction'], '偏向本人左侧')
        self.assertEqual(self.one('leg_length_diff', {'C15': (230, 480)})['direction'], '本人左侧较大')
        self.assertEqual(self.one('knee_offset_left', {'C13': (205, 360)})['direction'], '膝偏向内侧')
        self.assertEqual(self.one('knee_offset_right', {'C14': (140, 360)})['direction'], '膝偏向外侧')

    def test_side_view_reads_forward_and_backward(self):
        pts = {'C3': (230, 75), 'C4': (228, 75), 'C5': (200, 130), 'C6': (196, 130), 'C11': (200, 260), 'C12': (196, 260), 'C0': (262, 80)}
        m = self.one('ear_shoulder_right', pts, {'view': 'side', 'facing': 'image_right'})
        self.assertEqual((m['status'], m['direction'], m['fact']), ('outside_range', '上端向前倾', 'forward')); self.assertIn('超过同类照片里约', m['verdict'])
        self.assertEqual(self.one('ear_shoulder_left', pts, {'view': 'side', 'facing': 'image_right'})['status'], 'not_applicable')   # 远侧不看

    def test_small_difference_has_no_direction(self):
        m = self.one('shoulder_line', {'C5': (250, 132)})
        self.assertEqual((m['status'], m['direction']), ('possible_difference', '本人左侧较低'))   # 1.1°：约七成把握，也说出来
        m = self.one('shoulder_line', {'C5': (250, 131)}); self.assertEqual((m['status'], m['direction']), ('not_distinguishable', '')); self.assertIn('看不出来', m['meaning'])
        m = self.one('shoulder_line', {'C5': (250, 134)})   # 2.3°：超过八成范围，没超过 95% 范围
        self.assertEqual((m['status'], m['direction']), ('likely_difference', '本人左侧较低'))
        self.assertEqual(self.one('knee_offset_left', {'C13': (228, 360)})['direction'], '偏向哪边分辨不出')

    def test_tilted_camera_blocks_the_conclusion(self):
        self.assertEqual(self.one('shoulder_line', LOWER_LEFT, {'camera': 'tilted'})['status'], 'descriptive')
        self.assertEqual(self.one('shoulder_vs_hip_line', LOWER_LEFT, {'camera': 'tilted'})['status'], 'clear_difference')

    def test_motion_has_no_symmetry_reference(self):
        self.assertEqual(self.one('shoulder_line', LOWER_LEFT, {'posture': 'running'})['status'], 'descriptive')

    def test_common_small_asymmetry_is_not_a_problem(self):
        s = session(); s.engine.points.update({'C1': (218, 70), 'C2': (198, 70)}); m = prepare(s, measures=['head_offset'])[0]   # 偏 6%：能测出来，但很常见
        self.assertIn(m['status'], ('likely_difference', 'clear_difference')); self.assertTrue(m['common']); self.assertIsNone(m['fact']); self.assertIn('很常见', m['verdict'])
        d = do(s, 'submit_report', **empty(s))[0]; self.assertTrue(d['accepted'], d); self.assertIn('没有发现需要注意的地方：头相对肩侧偏', d['report_markdown'])
        s = session(); s.engine.points.update({'C1': (232, 70), 'C2': (212, 70)}); m = prepare(s, measures=['head_offset'])[0]; self.assertEqual((m['common'], m['fact']), (False, 'difference')); self.assertIn('90%', m['verdict'])

    def test_standing_straighter_than_others_is_fine(self):
        saved = dict(helpers.REFERENCE['scenes']['standing.side']); helpers.REFERENCE['scenes']['standing.side']['knee'] = {'n': 99, 'quantiles': [145, 150, 160, 168, 172, 175, 177]}
        try:
            pts = {'C3': (205, 75), 'C4': (203, 75), 'C5': (200, 130), 'C6': (196, 130), 'C11': (200, 260), 'C12': (196, 260), 'C0': (262, 80), 'C14': (196, 360), 'C16': (196, 455)}; side = {'view': 'side', 'facing': 'image_right'}
            self.assertEqual(self.one('knee_right', pts, side)['status'], 'descriptive'); self.assertEqual(self.one('knee_right', {**pts, 'C14': (230, 360)}, side)['fact'], 'below')
        finally:
            helpers.REFERENCE['scenes']['standing.side'] = saved

    def test_published_ranges(self):
        pts = {'C5': (200, 130), 'C6': (196, 130), 'C8': (200, 200), 'C10': (260, 215), 'C11': (200, 260), 'C12': (196, 260), 'C0': (262, 80), 'C14': (290, 265), 'C16': (285, 360)}; side = {'posture': 'sitting', 'view': 'side', 'facing': 'image_right'}
        m = self.one('elbow_right', pts, side); self.assertEqual((m['status'], m['fact']), ('within_range', None)); self.assertIn('90～120', m['verdict'])
        m = self.one('elbow_right', {**pts, 'C10': (235, 265)}, side); self.assertEqual((m['status'], m['fact']), ('outside_range', 'above')); self.assertIn('手肘伸得更直', m['verdict'])
        m = self.one('trunk_axis', {**pts, 'C5': (260, 140), 'C6': (256, 140)}, side); self.assertEqual((m['status'], m['fact']), ('outside_range', 'forward'))

    def test_unusable_points(self):
        self.assertEqual(self.one('shoulder_line', None, {'not_visible': ['shoulders']})['status'], 'unusable')
        self.assertIn('画面外', self.one('leg_length_diff', {'C15': (230, 520)})['reason'])
        self.assertEqual(self.one('eye_line')['status'], 'unusable')

    def test_error_sources_point_to_the_weak_point(self):
        e = session().engine; r = e.predict(None, [0, 0, 1, 1]); r['points'][e.posture._IDS['C11']]['radius95_px'] = 40.0
        top = measures.error_sources('shoulder_vs_hip_line', r, e.posture)[0]
        self.assertEqual(top['point'], 'C11'); self.assertGreater(top['share'], 0.9)


SIDE = {'C0': (262, 80), 'C1': (255, 70), 'C2': (256, 70), 'C3': (230, 75), 'C4': (228, 75), 'C5': (202, 130), 'C6': (196, 130), 'C11': (202, 260), 'C12': (196, 260),
        'C9': (280, 200), 'C10': (150, 240), 'C13': (170, 360), 'C14': (240, 350), 'C15': (120, 380), 'C16': (260, 455)}   # 朝画面右侧跑


class LiveRunLessons(unittest.TestCase):
    """真实 LLM 联调中出现过的问题。"""

    def side(self, points=None, names=('trunk_axis',), **kw):
        s = session(points={**SIDE, **(points or {})}, **kw); prepare(s, measures=list(names), posture='running', view='side', facing='image_right'); return s

    def problems(self, s, **kw):
        return ' '.join(do(s, 'submit_report', **empty(s, **kw))[0].get('problems', []))

    def test_front_and_back_limbs_come_from_coordinates(self):
        s = self.side(); facts = measures.position_facts(s.photos['photo1'].scene, s.photos['photo1'].result)
        self.assertEqual(facts, ['靠近镜头的是本人右侧（叠加图里的橙色点）', '左手腕在前，右手腕在后', '右膝在前，左膝在后', '右脚踝在前，左脚踝在后', '前面那条腿是本人右腿：小腿接近竖直，膝盖接近伸直'])

    def test_lean_must_match_the_measurement(self):
        s = self.side(); self.assertIn('和测量不符', self.problems(s, summary='躯干有一点后倾。')); self.assertNotIn('和测量不符', self.problems(s, summary='躯干没有前倾或后倾。'))
        s = self.side({'C5': (260, 130), 'C6': (254, 130)}); self.assertIn('和测量不符', self.problems(s, summary='上身往后靠。')); self.assertNotIn('和测量不符', self.problems(s, summary='上身向前倾。'))

    def test_overlapping_hips_do_not_explain_a_midpoint_measure(self):
        s = self.side(); P = s.engine.posture; r = s.photos['photo1'].result
        self.assertIsNone(measures.overlapping_pair('trunk_axis', r, P)); self.assertEqual(measures.overlapping_pair('hip_line', r, P), ('左髋', '右髋'))
        d, _ = do(s, 'diagnose', photo='photo1', measure='trunk_axis'); self.assertNotIn('short_distance', [c['cause'] for c in d['candidate_causes']])
        bad = {'measure': 'photo1.trunk_axis', 'text': '只能看个大概。', 'causes': [{'cause': 'short_distance', 'certainty': 'seen', 'evidence': '两个髋点几乎叠在一起'}]}
        self.assertIn('short_distance 不适用', self.problems(s, uncertain=[bad]))

    def test_hidden_parts_the_model_is_sure_about_need_a_look(self):
        s = session(); do(s, 'inspect_photo', photo='photo1'); scene = dict(photo='photo1', posture='standing', view='front', evidence='脸和胸口朝向镜头')
        d, _ = do(s, 'set_scene', **scene, not_visible=['ankles']); self.assertFalse(d['accepted']); self.assertIn('左踝', d['conflict'])
        self.assertTrue(do(s, 'set_scene', **scene, not_visible=['left_ankle'])[0]['accepted'])
        out = do(s, 'measure', photo='photo1', measures=['knee_offset_left', 'knee_offset_right'])[0]['results']; self.assertEqual([m['status'] for m in out], ['unusable', 'descriptive'])

    def test_oblique_uses_the_clearer_side(self):
        s = session(); r = s.engine.predict(None, [0, 0, 1, 1])
        for i in ('C6', 'C8', 'C10'):
            r['points'][s.engine.posture._IDS[i]]['radius95_px'] = 30.0
        self.assertEqual(measures.clearer_side(r), 'left'); plan = measures.plan({'posture': 'sitting', 'view': 'oblique', 'clear_side': 'left'})
        self.assertIn('elbow_left', plan['optional']); self.assertNotIn('elbow_right', plan['optional'])

    def test_camera_tilt_and_advice_are_controlled(self):
        s = session(); prepare(s); self.assertIn('没有说手机拍歪', self.problems(s, summary='手机又略歪，只能看个大概。'))
        s = session(); prepare(s); self.assertTrue(do(s, 'submit_report', **empty(s, retake=['让身体偏一点角度']))[1])
        self.assertIn('穿贴身衣服', do(s, 'submit_report', **empty(s, retake=['clothing', 'side']))[0]['report_markdown'])

    def test_short_names_are_understood(self):
        s = session(); prepare(s); self.assertFalse(do(s, 'view_region', photo='photo1', part='feet')[1]); self.assertFalse(do(s, 'view_region', photo='photo1', part='left_knee')[1])
        self.assertIn('recognise', knowledge.lookup('running'))

    def test_wrong_facing_is_questioned(self):
        feet = {'W17': (160, 395), 'W18': (158, 396), 'W19': (115, 390), 'W20': (300, 470), 'W21': (298, 471), 'W22': (255, 465)}   # 鼻子和脚尖都朝画面右
        s = session(points={**SIDE, **feet}); do(s, 'inspect_photo', photo='photo1'); scene = dict(photo='photo1', posture='walking', view='side', evidence='一脚在前一脚在后')
        d, _ = do(s, 'set_scene', **scene, facing='image_left'); self.assertFalse(d['accepted']); self.assertIn('鼻子和脚尖都指向画面右边', d['conflict'])
        self.assertTrue(do(s, 'set_scene', **scene, facing='image_right')[0]['accepted'])
        s = session(points={**SIDE, **feet}); do(s, 'inspect_photo', photo='photo1'); self.assertTrue(do(s, 'set_scene', **scene, facing='image_right')[0]['accepted'])

    def test_turned_body_is_not_compared(self):
        pts = {**SIDE, 'C5': (230, 130), 'C6': (176, 130), 'C4': (235, 75)}; s = session(points=pts); do(s, 'inspect_photo', photo='photo1')   # 肩宽约 0.42 倍躯干长
        scene = dict(photo='photo1', posture='walking', view='side', facing='image_right', evidence='身体朝画面右侧'); d, _ = do(s, 'set_scene', **scene); self.assertIn('更像斜侧', d['conflict'])
        do(s, 'set_scene', **scene); do(s, 'measure', photo='photo1', measures=['ear_shoulder_right']); m = s.photos['photo1'].measured['ear_shoulder_right']
        self.assertEqual((m['status'], m['fact']), ('descriptive', None)); self.assertIn('朝镜头转', m['caveats'][-1])

    def test_nearly_side_is_not_oblique(self):
        s = session(points=SIDE); do(s, 'inspect_photo', photo='photo1')
        d, _ = do(s, 'set_scene', photo='photo1', posture='running', view='oblique', facing='image_right', evidence='身体朝画面右侧'); self.assertFalse(d['accepted']); self.assertIn('更像侧面', d['conflict'])

    def test_seen_claims_must_fit_the_coordinates(self):
        s = self.side(); arms = lambda key: [{'advice': key, 'based_on': 'seen', 'why': '照片里看着是这样。'}]
        self.assertIn('小腿接近竖直', self.problems(s, advice=arms('run_land_under')))   # 前腿小腿竖直，不能说落脚太靠前
        self.assertIn('和坐标不符', self.problems(s, observations=[{'photo': 'photo1', 'text': '前脚落地时小腿往前探'}])); self.assertIn('看不出“摆臂幅度”', self.problems(s, summary='整体不错，只是摆臂幅度偏小。'))
        s = self.side({'C13': (170, 360), 'C14': (240, 350), 'C16': (330, 440)}); self.assertNotIn('接近竖直', self.problems(s, advice=arms('run_land_under')))
        s = self.side({'C8': (170, 190), 'C10': (232, 200)}, names=('trunk_axis', 'elbow_right')); self.assertEqual(s.photos['photo1'].measured['elbow_right']['status'], 'within_range')
        self.assertNotIn('run_arms', json.dumps(do(s, 'measure', photo='photo1', measures=['elbow_right'])[0]['advice_options'])); self.assertIn('和测量不符', self.problems(s, advice=arms('run_arms')))

    def test_every_visible_habit_is_answered(self):
        s = self.side(); self.assertIn('还没有回答', self.problems(s, seen_check=[]))
        full = empty(s)['seen_check']; yes = [{**c, 'seen': 'yes'} if c['advice'] == 'run_look_ahead' else c for c in full]; self.assertIn('建议里请选上', self.problems(s, seen_check=yes))
        self.assertIn('不能用 based_on=seen', self.problems(s, seen_check=full, advice=[{'advice': 'run_look_ahead', 'based_on': 'seen', 'why': '低头看脚。'}]))

    def test_program_ranges_may_be_quoted(self):
        s = self.side({'C8': (170, 190), 'C10': (232, 200)}, names=('trunk_axis', 'elbow_right')); self.assertNotIn('不要自己写数值', self.problems(s, summary='手肘接近 90 度，很合适。')); self.assertIn('不要自己写数值', self.problems(s, summary='手肘大约 73 度。'))



class ReadFirst(unittest.TestCase):
    """先读懂照片里的人在做什么，再判断和给建议。"""

    def sitting(self, **about):
        s = session(points={'C0': (262, 80), 'C3': (205, 75), 'C4': (203, 75), 'C5': (200, 130), 'C6': (196, 130), 'C11': (200, 260), 'C12': (196, 260), 'C13': (295, 268), 'C14': (290, 265), 'C15': (290, 365), 'C16': (285, 360)})
        do(s, 'inspect_photo', photo='photo1'); read(s, **about); prepare(s, measures=['trunk_axis'], posture='sitting', view='side', facing='image_right'); return s

    def names(self, s):
        return {k: [o['advice'] for o in v] for k, v in advice.options(s).items()}

    def problems(self, s, **kw):
        return ' '.join(do(s, 'submit_report', **empty(s, **kw))[0].get('problems', []))

    def test_scene_needs_the_reading(self):
        s = session(); do(s, 'inspect_photo', photo='photo1'); result, failed = tools.call(s, 'set_scene', {'photo': 'photo1', 'posture': 'standing', 'view': 'front', 'evidence': '脸和胸口朝向镜头'})
        self.assertTrue(failed); self.assertIn('describe_photo', result.data['error'])
        self.assertIn('诊断', read(s, doing='站着，看起来有脊柱侧弯')['error']); self.assertIn('只能选一个', read(s, contact=['backrest', 'no_back_support'])['error'])
        do(s, 'inspect_photo', photo='photo1'); read(s); do(s, 'inspect_photo', photo='photo1', box=[0.7, 0.0, 1.0, 0.3]); self.assertIsNone(s.photos['photo1'].about)   # 换了人要重新读

    def test_reading_and_posture_must_agree(self):
        s = session(); do(s, 'inspect_photo', photo='photo1'); read(s, activity='walking_daily', doing='在路边平常地走路'); d, _ = do(s, 'set_scene', photo='photo1', posture='standing', view='front', evidence='脸和胸口朝向镜头')
        self.assertFalse(d['accepted']); self.assertIn('平常走路', d['conflict'])

    def test_reading_opens_and_closes_advice(self):
        s = self.sitting(activity='talking', doing='坐在椅子上和旁边的人说话', legs='crossed_knee', contact=['backrest']); n = self.names(s)
        self.assertEqual(n['from_your_reading'], ['sit_uncross']); self.assertNotIn('sit_screen_up', sum(n.values(), [])); self.assertIn('sit_uncross', self.problems(s, advice=[{'advice': 'sit_breaks', 'based_on': 'general', 'why': '说话时一坐很久。'}]))
        self.assertIn('不适合他当时在做的事', self.problems(s, advice=[{'advice': 'sit_screen_up', 'based_on': 'seen', 'why': '屏幕太低。'}]))
        s = self.sitting(activity='screen_work', doing='坐在桌前用笔记本电脑', legs='both_down', contact=['no_back_support']); n = self.names(s)
        self.assertIn('sit_back_support', n['from_your_reading']); self.assertIn('sit_screen_up', n['only_if_you_see_it']); self.assertIn('和测量不符', self.problems(s, advice=[{'advice': 'sit_uncross', 'based_on': 'seen', 'why': '跷着腿。'}]))

    def test_deviation_is_explained_by_the_activity(self):
        for activity, doing, expect in (('carrying', '站着，右手扶着一块大板子', True), ('resting', '在路边自然地站着', False)):
            s = session(points=LOWER_LEFT); do(s, 'inspect_photo', photo='photo1'); read(s, activity=activity, doing=doing, moment='temporary'); prepare(s)
            text = do(s, 'submit_report', **empty(s))[0]['report_markdown']; self.assertEqual('两边肩膀会不一样高' in text, expect); self.assertNotIn(doing, text)   # 场景只在后台用

    def test_careful_walkers_are_told_to_watch_the_road(self):
        feet = {'W17': (160, 395), 'W18': (158, 396), 'W19': (115, 390), 'W20': (300, 470), 'W21': (298, 471), 'W22': (255, 465)}
        s = session(points={**SIDE, **feet}); do(s, 'inspect_photo', photo='photo1'); read(s, activity='walking_careful', doing='拄着手杖在碎石路上慢慢走', looking='down', contact=['cane'], moment='temporary')
        prepare(s, measures=['trunk_axis'], posture='walking', view='side', facing='image_right'); n = sum(self.names(s).values(), []); self.assertIn('walk_then_look_up', n); self.assertNotIn('run_look_ahead', n); self.assertNotIn('walk_general', n)

    def test_temporary_pose_is_not_forced_into_advice(self):
        for moment, forced in (('temporary', False), ('lasting', True)):
            s = self.sitting(activity='talking', doing='坐在椅子上和旁边的人说话', legs='crossed_knee', contact=['backrest'], moment=moment)
            self.assertEqual('请选上' in self.problems(s, advice=[{'advice': 'sit_breaks', 'based_on': 'general', 'why': '说话时一坐很久。'}]), forced)

    def test_ball_players_are_not_judged_as_runners(self):
        s = session(points={**SIDE, 'C8': (170, 190), 'C10': (182, 140)}); do(s, 'inspect_photo', photo='photo1'); read(s, activity='ball_sport', doing='在草地上追着足球跑'); prepare(s, measures=['elbow_right'], posture='running', view='side', facing='image_right')
        self.assertIsNotNone(s.photos['photo1'].measured['elbow_right']['fact']); self.assertNotIn('run_arms', sum(self.names(s).values(), []))


class Checkup(unittest.TestCase):
    """站立照是主要用途：从头到脚说清哪里不正、怎么调整、练什么。"""

    def check(self, points=None, **scene):
        s = session(points=points); prepare(s, **scene); d, failed = do(s, 'check_posture', photo='photo1'); self.assertFalse(failed, d); return s, d

    def submit(self, s, **kw):
        return do(s, 'submit_report', **empty(s, **kw))[0]

    def item(self, s, key):
        return next(c for c in s.photos['photo1'].checkup if c['item'] == key)

    def test_low_shoulder_becomes_a_finding_with_training(self):
        s, d = self.check(LOWER_LEFT); self.assertEqual(self.item(s, 'head_shift')['state'], 'ok')   # 高低肩不能算成头偏
        c = self.item(s, 'shoulders'); self.assertEqual((c['says'], c['amount'], c['sure'], c['side']), ('高低肩，左肩低、右肩高', 3, 'sure', '左'))
        self.assertEqual(d['results'][0]['item'], '两肩平不平'); self.assertIn('photo1.shoulder_line', d['must_mention']); self.assertIn('standing_row', d['suggested_training'])
        out = self.submit(s); self.assertTrue(out['accepted'], out); text = out['report_markdown']
        order = [text.index(h) for h in ('## 总体', '## 从头到脚', '## 这样练', '## 复查', '## 全部测量')]; self.assertEqual(order, sorted(order))
        for part in ('最该管的：高低肩，左肩低、右肩高', '**肩：高低肩，左肩低、右肩高。**明显，约 11.3°，很有把握', '这样调整：先耸肩再完全放松', '3 组，每组 8 次', '颈侧拉伸多拉偏高的右侧', '再拍一张侧面', '找医生或康复师', 'https://orthoinfo.aaos.org'):
            self.assertIn(part, text)

    def test_straight_person_gets_base_training(self):
        s, d = self.check(); self.assertNotIn('off', {c['state'] for c in s.photos['photo1'].checkup}); text = self.submit(s)['report_markdown']
        self.assertIn('没有比较明显的歪斜', text); self.assertIn('两肩一样高', text); self.assertIn('靠墙站', text)

    def test_directions_are_the_persons_own(self):
        right = {'C5': (230, 130), 'C6': (130, 130)}   # 肩整体移向画面左边，正面照里是本人右侧
        s, _ = self.check(right); self.assertEqual(self.item(s, 'whole_lean')['says'], '整个人往右斜'); self.assertEqual(self.item(s, 'trunk_lean')['state'], 'off')
        s, _ = self.check(right, view='back', facing='away'); self.assertEqual(self.item(s, 'whole_lean')['side'], '右') if s.photos['photo1'].checkup and any(c['item'] == 'whole_lean' and c['state'] == 'off' for c in s.photos['photo1'].checkup) else None
        s, _ = self.check({'C13': (205, 360)}); self.assertEqual(self.item(s, 'knee_left')['says'], '左膝往里扣'); self.assertIn('clamshell', self.item(s, 'knee_left')['train'])

    def test_same_lean_is_said_once(self):
        s, _ = self.check({'C5': (265, 130), 'C6': (165, 130)}); states = {self.item(s, k)['state'] for k in ('trunk_lean', 'trunk_shift', 'whole_lean')}; self.assertIn('merged', states); self.assertIn('off', states)

    def test_tilted_camera_is_not_called_crooked(self):
        s, _ = self.check(LOWER_LEFT, camera='tilted'); c = self.item(s, 'shoulders'); self.assertEqual(c['state'], 'lost'); self.assertIn('手机拍歪', c['says']); self.assertIn('说不准的', self.submit(s)['report_markdown'])

    def test_side_view_compares_with_others(self):
        saved = dict(helpers.REFERENCE['scenes']['standing.side']); helpers.REFERENCE['scenes']['standing.side']['hip_sway'] = {'n': 99, 'quantiles': [-2, 0, 2, 3, 5, 6, 7]}
        try:
            pts = {'C0': (262, 80), 'C1': (255, 70), 'C2': (256, 70), 'C3': (262, 78), 'C4': (260, 78), 'C5': (202, 130), 'C6': (198, 130), 'C11': (242, 260), 'C12': (238, 260), 'C13': (222, 360), 'C14': (218, 360), 'C15': (202, 455), 'C16': (198, 455)}
            s, d = self.check(pts, view='side', facing='image_right'); self.assertEqual(self.item(s, 'head_forward')['says'], '头往前探'); self.assertEqual(self.item(s, 'hip_forward')['says'], '胯往前顶')
            self.assertTrue({'hunched_back', 'belly_forward'} <= {i['item'] for i in d['look_at_the_photo']}); self.assertIn('再拍一张正面', self.submit(s)['report_markdown'])
        finally:
            helpers.REFERENCE['scenes']['standing.side'] = saved

    def test_visible_problems_need_a_place_and_open_training(self):
        s, _ = self.check(); look = empty(s)['look']; self.assertIn('look 还没有回答', ' '.join(self.submit(s, look=look[1:])['problems']))
        yes = [{**a, 'answer': 'yes'} if a['item'] == 'rounded_shoulders' else a for a in look]; self.assertIn('写清在照片哪里', ' '.join(self.submit(s, look=yes)['problems']))
        yes = [{**a, 'where': '两肩往前扣，手背朝前'} if a['answer'] == 'yes' else a for a in yes]; d = self.submit(s, look=yes); self.assertTrue(d['accepted'], d)
        self.assertIn('**肩：圆肩含胸，肩膀往前扣。**看图判断', d['report_markdown']); self.assertIn('贴墙开肩', d['report_markdown'])

    def test_sitting_gets_both_training_and_daily_habits(self):
        s = session(points={'C0': (262, 80), 'C3': (205, 75), 'C4': (203, 75), 'C5': (200, 130), 'C6': (196, 130), 'C11': (200, 260), 'C12': (196, 260), 'C13': (295, 268), 'C14': (290, 265), 'C15': (290, 365), 'C16': (285, 360)})
        do(s, 'inspect_photo', photo='photo1'); read(s, activity='screen_work', doing='坐在桌前用笔记本电脑', legs='both_down', contact=['no_back_support']); scene = dict(photo='photo1', posture='sitting', view='side', facing='image_right', evidence='坐着，脸朝画面右侧')
        do(s, 'set_scene', **scene); do(s, 'set_scene', **scene) if s.photos['photo1'].conflict else None
        d, _ = do(s, 'check_posture', photo='photo1'); self.assertTrue(d['results']); self.assertIn('sit_back_support', json.dumps(d['advice_options'])); self.assertIn('trunk_axis', s.photos['photo1'].measured)
        out = self.submit(s, advice=[{'advice': 'sit_back_support', 'based_on': 'seen', 'why': '背后没有靠。'}, {'advice': 'sit_elbows', 'based_on': 'measurement', 'why': '手肘弯得太紧。'}]); self.assertTrue(out['accepted'], out); self.assertIn('## 平时这样做', out['report_markdown'])

    def test_training_must_fit_the_findings(self):
        s, _ = self.check(LOWER_LEFT); plan = lambda *keys: [{'exercise': k, 'why': '针对这次的偏差。'} for k in keys]
        self.assertIn('还没有针对', ' '.join(self.submit(s, training=plan('wall_check', 'chin_tuck', 'bird_dog'))['problems'])); self.assertIn('对不上', ' '.join(self.submit(s, training=plan('neck_side_stretch', 'standing_row', 'hip_adduction'))['problems']))
        self.assertIn('3 到 5 个', ' '.join(self.submit(s, training=plan('standing_row'))['problems'])); self.assertIn('必须说到', ' '.join(self.submit(s, findings=[])['problems']))

    def test_summary_is_about_posture(self):
        s, _ = self.check(LOWER_LEFT); self.assertIn('不要谈照片', ' '.join(self.submit(s, summary='这张照片误差较大，建议重拍。')['problems'])); page = (self.submit(s) and (s.folder / 'report.html')).read_text(encoding='utf-8')
        self.assertIn('<a href="https://', page); self.assertIn('<details>', page); self.assertEqual(page.count('<ul>'), page.count('</ul>'))

    def test_face_comes_from_the_close_up(self):
        e = FakeEngine(config()); boxes = []; plain = e.predict
        def predict(image, box):
            boxes.append(list(box)); r = plain(image, box); r['points'][e.posture._IDS['F30']]['x'] += 5 * (len(boxes) - 1); return r
        e.predict = predict; one = plain(None, [0, 0, 1, 1]); r = e.measure(__import__('PIL.Image', fromlist=['Image']).new('RGB', (400, 500)), [110, 30, 180, 455]); q = {p['id']: p for p in r['points']}
        self.assertEqual(len(boxes), 2); self.assertLess(boxes[1][3], 200); self.assertEqual(q['F30']['x'] - one['points'][e.posture._IDS['F30']]['x'], 5); self.assertEqual(q['C5']['x'], 250); self.assertEqual({m['measure'] for m in r['measures']}, set(knowledge.table('measures')))


class Advice(unittest.TestCase):
    """坐、走、跑时的日常做法。"""

    def submit(self, s, **kw):
        return do(s, 'submit_report', **empty(s, **kw))[0]

    def test_advice_needs_a_reason(self):
        s = session(points=SIDE); prepare(s, measures=['trunk_axis'], posture='running', view='side', facing='image_right'); bent = {'advice': 'run_not_bent', 'based_on': 'measurement', 'why': '上身往前折。'}
        self.assertIn('测量结果不支持', ' '.join(self.submit(s, advice=[bent])['problems'])); self.assertIn('不适合照片里的姿势', ' '.join(self.submit(s, advice=[{**bent, 'advice': 'sit_breaks'}])['problems'])); self.assertIn('至少给一条', ' '.join(self.submit(s, advice=[])['problems']))
        d = self.submit(s, advice=[{'advice': 'run_look_ahead', 'based_on': 'seen', 'why': '低头看着脚下。'}]); self.assertTrue(d['accepted'], d); self.assertIn('https://www.hss.edu', d['report_markdown'])


class Scene(unittest.TestCase):
    def test_conflict_needs_a_second_look(self):
        s = session(); do(s, 'inspect_photo', photo='photo1')
        wrong = dict(photo='photo1', posture='standing', view='side', facing='image_left', evidence='测试用的错误判断')
        self.assertFalse(do(s, 'set_scene', **wrong)[0]['accepted']); self.assertTrue(do(s, 'measure', photo='photo1', measures=['knee_left'])[1])
        self.assertTrue(do(s, 'set_scene', **{**wrong, 'view': 'front', 'facing': 'camera'})[0]['accepted'])

    def test_points_at_the_edge_ask_for_a_look(self):
        low = {'C15': (230, 496), 'C16': (170, 496)}; s = session(points=low); do(s, 'inspect_photo', photo='photo1')
        scene = dict(photo='photo1', posture='standing', view='front', evidence='脸和胸口朝向镜头'); d, _ = do(s, 'set_scene', **scene)
        self.assertFalse(d['accepted']); self.assertIn('ankles', d['conflict']); self.assertTrue(do(s, 'set_scene', **scene, not_visible=['ankles', 'feet'])[0]['accepted'])
        self.assertEqual(do(s, 'measure', photo='photo1', measures=['leg_length_diff'])[0]['results'][0]['status'], 'unusable')

    def test_misplaced_points_are_rejected_only_after_a_look(self):
        s = session(points=LOWER_LEFT); prepare(s); why = '点落在背包带上，看不到肩的轮廓'
        self.assertTrue(do(s, 'reject_points', photo='photo1', points=['C5'], reason=why)[1]); do(s, 'view_region', photo='photo1', part='shoulders')
        d, _ = do(s, 'reject_points', photo='photo1', points=['C5'], reason=why); self.assertEqual(set(d['no_longer_usable']), {'shoulder_line', 'shoulder_vs_hip_line'})
        m = do(s, 'measure', photo='photo1', measures=['shoulder_line'])[0]['results'][0]; self.assertEqual(m['status'], 'unusable'); self.assertIn(why, m['reason'])
        do(s, 'inspect_photo', photo='photo1', box=[0.1, 0.05, 0.9, 0.98]); self.assertEqual(s.photos['photo1'].rejected, {})

    def test_order_and_arguments_are_enforced(self):
        s = session(); self.assertTrue(do(s, 'measure', photo='photo1', measures=['knee_left'])[1])
        self.assertTrue(do(s, 'set_scene', photo='photo1', posture='flying', view='front', evidence='abcdefg')[1])
        do(s, 'inspect_photo', photo='photo1')
        self.assertIn('facing', do(s, 'set_scene', photo='photo1', posture='standing', view='side', evidence='侧面的依据在这里')[0]['error'])
        self.assertTrue(do(s, 'inspect_photo', photo='photo9')[1]); self.assertTrue(do(s, 'rm_rf')[1])

    def test_people_and_boxes(self):
        s = session(people=2); d, _ = do(s, 'inspect_photo', photo='photo1'); self.assertEqual(len(d['people']), 2)
        self.assertTrue(do(s, 'inspect_photo', photo='photo1', person=3)[1])
        d, _ = do(s, 'inspect_photo', photo='photo1', box=[0.1, 0.05, 0.9, 0.98]); self.assertEqual(d['measured_person_box'], [0.1, 0.05, 0.9, 0.98])
        d, failed = do(session(people=0), 'inspect_photo', photo='photo1'); self.assertFalse(failed); self.assertEqual(d['people'], [])

    def test_choose_does_not_cache_across_selections(self):
        s = session()
        p = s.photos['photo1']
        box = [110, 30, 180, 455]
        with patch.object(s.engine, 'predict', wraps=s.engine.predict) as predict:
            s.choose(p, box)
            self.assertEqual(predict.call_count, 2)
            expected = p.result
            s.choose(p, box)
            self.assertEqual(predict.call_count, 4)
            self.assertEqual(p.result, expected)
        self.assertEqual(expected, s.engine.measure(p.image, box))

    def test_choose_recomputes_after_expansion(self):
        s = session()
        p = s.photos['photo1']
        short = [110, 30, 180, 250]
        with patch.object(s.engine, 'predict', wraps=s.engine.predict) as predict:
            s.choose(p, short)
        boxes = [call.args[1] for call in predict.call_args_list]
        self.assertEqual(len(boxes), 3)
        self.assertEqual(boxes[0], short)
        self.assertNotEqual(boxes[1], short)
        self.assertEqual(boxes[1], p.box)
        self.assertEqual(p.result, s.engine.measure(p.image, p.box))
        self.assertEqual(p.quality, engine.photo_quality(p.image, p.box))

    def test_cli_auto_and_explicit_boxes(self):
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from posture_harness import __main__ as cli
        s = session()
        e = s.engine
        for box in (None, [110, 30, 180, 250]):
            args = SimpleNamespace(photo=s.photos['photo1'].path, box=box, posture='standing',
                                   view='front', facing='camera', all=False, why=False, output=None)
            with patch.object(engine, 'Engine', return_value=e), redirect_stdout(io.StringIO()), \
                    patch.object(e, 'predict', wraps=e.predict) as predict:
                cli.measure(s.config, args)
            self.assertEqual(predict.call_count, 2)
            if box:
                self.assertEqual(predict.call_args_list[0].args[1], box)

    def test_cut_off_legs_widen_the_box(self):
        r = FakeEngine(config()).predict(None, [110, 30, 180, 250])
        x, y, w, h = engine.widen_box(r, (400, 500), [110.0, 30.0, 180.0, 250.0]); self.assertGreater(y + h, 470)
        self.assertIsNone(engine.widen_box(r, (400, 500), [110.0, 30.0, 180.0, 455.0]))


class Report(unittest.TestCase):
    def submit(self, s, **kw):
        return do(s, 'submit_report', **empty(s, **kw))[0]

    def finding(self, text='本人左肩在画面里低一些。', measure='photo1.shoulder_line'):
        return {'measure': measure, 'text': text}

    def test_numbers_come_from_the_program(self):
        s = session(points=LOWER_LEFT); prepare(s); both = [self.finding(), self.finding(measure='photo1.shoulder_vs_hip_line')]
        for bad in ('肩线倾斜 11 度', '大约 12.5°', '偏了 3 cm', '倾斜十一度', '偏移百分之五'):
            self.assertIn('不要自己写数值', ' '.join(self.submit(s, summary=bad, findings=both)['problems']), bad)
        s.report_attempts = 0; d = self.submit(s, summary='肩线是 {photo1.shoulder_line}，有一定程度的倾斜。', findings=both); self.assertTrue(d['accepted'], d)
        self.assertIn('肩线是 11.3°（±1.7°，八成把握），本人左侧较低', d['report_markdown'])
        page = (s.folder / 'report.html').read_text(encoding='utf-8'); self.assertIn('data:image/jpeg', page); self.assertNotIn('{photo1', page)

    def test_unmeasured_or_contradicting_claims_are_rejected(self):
        s = session(points={'C5': (250, 131)}); prepare(s)
        say = lambda **k: ' '.join(self.submit(s, findings=[self.finding(**k)]).get('problems', []))
        self.assertIn('没有测过', say(measure='photo1.hip_line')); self.assertIn('不要说“明显”', say(text='左肩明显低'))
        self.assertIn('没有测过', ' '.join(self.submit(s, summary='{photo1.trunk_shift}')['problems']))
        self.assertEqual(say(text='看不出一侧肩明显偏高，也没有肩和髋明显不平行的迹象。'), '')

    def test_clear_difference_cannot_be_left_out(self):
        s = session(points=LOWER_LEFT); prepare(s); self.assertIn('必须说到', ' '.join(self.submit(s, findings=[])['problems']))

    def test_diagnosis_is_rejected_but_can_be_declined(self):
        s = session(); prepare(s)
        for bad in ('可能有脊柱侧弯。', '看起来是骨盆前倾', '有 X 型腿', 'This suggests scoliosis.'):
            self.assertIn('诊断', ' '.join(self.submit(s, summary=bad).get('problems', [])), bad)
        self.assertTrue(self.submit(s, summary='照片不能判断有没有脊柱侧弯。')['accepted'])

    def test_causes_need_a_look_at_the_right_place(self):
        s = session(halfwidth=40.0); prepare(s, measures=['shoulder_vs_hip_line'])
        cause = {'cause': 'loose_clothing', 'certainty': 'seen', 'evidence': '上衣下摆盖住了两侧髋部'}
        doubt = {'measure': 'photo1.shoulder_vs_hip_line', 'text': '髋线不稳，只能看个大概。', 'causes': [cause]}
        do(s, 'view_region', photo='photo1', part='ears')
        self.assertIn('还没有放大看过', ' '.join(self.submit(s, uncertain=[doubt])['problems']))
        d, _ = do(s, 'diagnose', photo='photo1', measure='shoulder_vs_hip_line'); self.assertTrue(set(d['look_at']) <= {'C5', 'C6', 'C11', 'C12'})
        self.assertIn('bad_karma', self.submit(s, uncertain=[{**doubt, 'causes': [{**cause, 'cause': 'bad_karma'}]}])['error'])
        d = self.submit(s, uncertain=[doubt]); self.assertTrue(d['accepted'], d); self.assertIn('照片中看到上衣下摆盖住了两侧髋部', d['report_markdown'])

    def test_exercise_focus_never_contradicts_itself(self):
        """头往右歪（更该管）要多拉右侧，左肩高（次要）要多拉左侧：颈侧拉伸只写最该管的那一侧。"""
        from posture_harness import report
        rows = [{'says': '头往右歪', 'train': ['neck_side_stretch'], 'focus': '颈侧拉伸时，头往左边歪，多拉右侧的脖子', 'rank': 2.0},
                {'says': '高低肩，右肩低、左肩高', 'train': ['neck_side_stretch'], 'focus': '颈侧拉伸多拉偏高的左侧', 'rank': 0.7}]
        saved = report.checkup.off; report.checkup.off = lambda *a, **k: rows
        try:
            text = '\n'.join(report._training(None, {'training': [{'exercise': 'neck_side_stretch', 'why': ''}]}, ()))
        finally:
            report.checkup.off = saved
        self.assertEqual(text.count('重点：'), 1); self.assertIn('多拉右侧的脖子', text); self.assertNotIn('偏高的左侧', text)
        self.assertIn('头往右歪；高低肩', text)   # 两个偏差仍都列在“针对”里

    def test_every_photo_is_accounted_for(self):
        s = session(photos=2); prepare(s); self.assertIn('photo2', ' '.join(self.submit(s)['problems']))
        self.assertTrue(self.submit(s, skipped=[{'photo': 'photo2', 'reason': '照片里没有人。'}])['accepted'])

    def test_page_escapes_text(self):
        s = session(); prepare(s); self.assertTrue(self.submit(s, summary='<script>alert(1)</script>')['accepted'])
        self.assertNotIn('<script>alert', (s.folder / 'report.html').read_text(encoding='utf-8'))


class Privacy(unittest.TestCase):
    def test_metadata_never_leaves(self):
        exif = Image.Exif(); exif[0x010F] = 'SECRETMAKER'; exif[0x0112] = 6
        with tempfile.TemporaryDirectory() as t:
            p = photo(t, size=(500, 400), exif=exif); self.assertIn(b'SECRETMAKER', p.read_bytes())
            image = engine.open_photo(p); self.assertEqual(image.size, (400, 500)); data = images.jpeg(image)   # 按拍摄方向摆正
            self.assertNotIn(b'SECRETMAKER', data); self.assertEqual(len(Image.open(io.BytesIO(data)).getexif()), 0)

    def test_consent_is_required_and_bound_to_the_text(self):
        old = consent.RECORD, consent.require
        with tempfile.TemporaryDirectory() as t:
            consent.RECORD = Path(t) / 'c.json'; consent.require = REAL_REQUIRE
            try:
                with self.assertRaises(consent.ConsentRequired):
                    session_module.Session(config(), FakeEngine(config()), [photo(t)])
                consent.RECORD.write_text(json.dumps({'terms_sha256': 'old'})); self.assertFalse(consent.given())
                consent.RECORD.write_text(json.dumps({'terms_sha256': consent.terms_hash()})); self.assertTrue(consent.given())
            finally:
                consent.RECORD, consent.require = old
        self.assertFalse([s['name'] for s in tools.SPECS if 'consent' in s['name']])


if __name__ == '__main__':
    unittest.main()
