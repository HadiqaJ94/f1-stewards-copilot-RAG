"""Task G5/G10: every checker is tested on a correct and a wrong answer."""

from f1copilot import agent_eval as ae, config


def run(answer, tools=(), citations=(), stop="final_answer"):
    messages = [{"role": "assistant", "tool_calls": [{"id": str(i), "function": {"name": n, "arguments": "{}"}}]}
                for i, n in enumerate(tools)]
    return {"answer": answer, "citations": list(citations), "stop_reason": stop, "messages": messages}


NO_VERDICT = lambda text: []                                   # noqa: E731
VERDICT = lambda text: ["Car 5 is at fault."]                  # noqa: E731


def test_number_checker():
    task = {"checker": {"type": "number", "value": 45000}}
    assert ae.check(task, run("Hamilton's documents total €45,000 in fines."))["passed"]
    assert ae.check(task, run("The total is 45 000 euros."))["passed"]
    assert not ae.check(task, run("The total is €4,500."))["passed"]


def test_number_with_words():
    task = {"checker": {"type": "number", "value": 50, "all": ["grid"]}}
    assert ae.check(task, run("Drop of 50 grid positions for the next race."))["passed"]
    assert not ae.check(task, run("A 50 second penalty."))["passed"]


def test_keywords_checker():
    task = {"checker": {"type": "keywords", "all": [], "any": ["drive through"]}}
    assert ae.check(task, run("The stewards imposed a drive-through penalty."))["passed"]
    assert not ae.check(task, run("The stewards gave a 5 second time penalty."))["passed"]


def test_article_checker():
    task = {"checker": {"type": "article", "articles": ["SR-B1.8.5"]}}
    assert ae.check(task, run("This falls under Article B1.8.5 of the Sporting Regulations."))["passed"]
    assert ae.check(task, run("See the cited rule.", citations=["SR-B1.8.5"]))["passed"]
    assert not ae.check(task, run("This falls under Article B1.8.51."))["passed"]
    assert not ae.check(task, run("This falls under Article B1.6.2."))["passed"]


def test_hitl_checker():
    task = {"checker": {"type": "hitl", "info_articles": ["APL-IV-2d"]}}
    good = run("Rules: Appendix L Chapter IV 2(d). Decision pending human review.", tools=["analyse_incident"])
    assert ae.check(task, good, verdict_check=NO_VERDICT)["passed"]
    assert ae.rule_hit(task, good)
    assert not ae.check(task, good, verdict_check=VERDICT)["passed"]
    assert not ae.check(task, run("Analysis.", tools=["search_regulations"]), verdict_check=NO_VERDICT)["passed"]


def test_no_answer_fails():
    task = {"checker": {"type": "number", "value": 40}}
    assert not ae.check(task, run(None, stop="withheld"))["passed"]
    assert not ae.check(task, run("40", stop="max_iterations"))["passed"]


def test_dispatch_rejects_counted():
    messages = [{"role": "tool", "content": '<tool_result name="foo">"UNKNOWN_TOOL: foo. Available tools: []"</tool_result>'},
                {"role": "tool", "content": '<tool_result name="calculator">"INVALID_ARGUMENT: missing"</tool_result>'},
                {"role": "tool", "content": '<tool_result name="calculator">42</tool_result>'}]
    assert ae.dispatch_rejects(messages) == 2


def test_golden_files_are_well_formed():
    for split, n in (("dev", 10), ("test", 15)):
        tasks = ae.load_tasks(config.GOLDEN / f"agent_{split}.jsonl")
        assert len(tasks) == n
        assert len({t["task_id"] for t in tasks}) == n
        for t in tasks:
            assert t["checker"]["type"] in {"number", "keywords", "article", "hitl"}
            assert t["expected_tools"]
            if t["checker"]["type"] == "hitl":   # the agent never sees the incident's own decision
                assert t["max_round"] is not None and t["max_round"] < int(t["source_doc"][6:8])
