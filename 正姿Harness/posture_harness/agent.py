"""API 模式的循环：让 LLM 用工具，直到交出合格的报告；之后可以继续追问。"""
from __future__ import annotations
import json

from . import knowledge, report, tools


class Agent:
    def __init__(self, session, provider, say=lambda text: None):
        self.session = session; self.provider = provider; self.say = say; self.turns = 0; self.usage = {'input': 0, 'cached': 0, 'output': 0}
        provider.start(knowledge.text('system_prompt.md'), tools.SPECS)

    def _turn(self):
        self.turns += 1; t = self.provider.turn()
        for k in self.usage:
            self.usage[k] += t.usage.get(k) or 0
        self.session.log('llm', turn=self.turns, text=t.text, calls=[c.name for c in t.calls], usage=t.usage, note=t.note)
        return t

    def _run_calls(self, t):
        out = []
        for c in t.calls:
            if t.note == 'cut' or c.arguments is None:
                out.append((c, json.dumps({'error': '参数不完整，没有执行。请重新调用。'}, ensure_ascii=False), [], True)); continue
            self.say(f'  · {c.name} {c.arguments.get("photo", "")} {c.arguments.get("measure", "")}'.rstrip())
            r, failed = tools.call(self.session, c.name, c.arguments); out.append((c, json.dumps(r.data, ensure_ascii=False), r.images, failed))
        self.provider.add_results(out)

    def analyse(self):
        s = self.session; limits = s.config['limits']; listing = '\n'.join(f'- {k}' for k in s.photos); reminders = 0
        relation = '用户说明这些照片是同一个人。' if s.same_person else '用户没有说明这些照片是不是同一个人，请分开评价。'
        self.provider.add_user(f"请分析这些照片：\n{listing}\n" + (relation + '\n' if len(s.photos) > 1 else '') + (f'用户想知道：{s.question}' if s.question else '用户没有提具体问题：请从头到脚告诉他哪里不正、该怎么调整、该练什么。'))
        while s.report is None and self.turns < limits['turns'] and s.report_attempts < limits['report_attempts']:
            t = self._turn()
            if t.calls:
                self._run_calls(t)
            elif reminders < 2:
                reminders += 1; s.log('reminder', text=t.text); self.provider.add_user('还没有提交报告。请继续用工具完成分析，最后调用 submit_report。')
            else:
                break
        if s.report is None:
            self.say('LLM 没有交出通过检查的报告，改用固定模板。'); report.fallback(s)
            s.log('fallback', turns=self.turns, report_attempts=s.report_attempts)
        s.log('usage', **self.usage, turns=self.turns)
        return s.report

    def ask(self, question):
        """报告之后的追问。回答里的数值同样只能来自程序。"""
        self.provider.add_user(question); fixes = 0; stop = self.turns + 15
        while self.turns < stop:
            t = self._turn()
            if t.calls:
                self._run_calls(t); continue
            problems = report.check_text(self.session, t.text, '回答')
            if not problems:
                answer = report.fill(self.session, t.text); self.session.log('answer', question=question, text=answer)
                return answer
            self.session.log('rejected', where='answer', problems=problems)
            if fixes == 2:
                break
            fixes += 1; self.provider.add_user('这段回答没有通过检查，用户还没有看到。请改写：\n' + '\n'.join(problems))
        answer = '这个问题没能得到通过检查的回答。已有的测量结果请看报告。'; self.session.log('answer', question=question, text=answer, failed=True)
        return answer
