"""A saved pending revision is evaluated without spending another generation."""
import unittest
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

from autoidea.refinement import run_direction, selection_score, evidence_gap
from autoidea.research import DIMENSIONS, parse_review
from test_workflow import scored_reply


class ResumeDraftTest(unittest.TestCase):
    def test_pending_scientific_improvement_is_kept_without_clearing_gate(self):
        def review(points,issue,contribution=None):
            scores=dict.fromkeys(DIMENSIONS,points)
            if contribution is not None:scores['contribution']=contribution
            raw=json.loads(scored_reply(scores,'checked'))
            raw['evidence_issue']=issue
            return parse_review(json.dumps(raw), check_position=True)
        weak=review(2,'needs evidence')
        better=review(4,'needs evidence')
        valid=review(3,None)
        no_contribution=review(5,'needs evidence',0)
        self.assertGreater(selection_score(better),selection_score(weak))
        self.assertGreater(selection_score(valid),selection_score(better))
        self.assertGreater(selection_score(weak),selection_score(no_contribution))
        self.assertEqual(evidence_gap(better),'needs evidence')

    def test_pending_draft_keeps_global_round_count_and_shared_evidence(self):
        seen = []
        def evaluate(data, proposal):
            seen.append((proposal,[r['check_id'] for r in data['input'].get('claim_checks',[])]))
            return parse_review(scored_reply(dict.fromkeys(DIMENSIONS,5 if proposal=='saved revision' else 1),'checked'))
        workflow=SimpleNamespace(evaluate=evaluate,generate=Mock(side_effect=AssertionError('must reuse saved draft')))
        topic={'id':'T1','draft':'original','seed':'original'}
        revisions=[{'topic_id':'T1','shared_checks':[1]}]
        checker=Mock()
        checker.check.return_value={'check_id':2,'claims':[]}
        with patch('autoidea.refinement.direction_decision',return_value={'action':'keep'}):
            status=run_direction(topic,{'research_task':'task'},checker,workflow,revisions,2,
                history=[{'check_id':1,'claims':[]}],pending_draft='saved revision')
        self.assertEqual(status,'perfect_review')
        self.assertEqual(len(revisions),2)
        self.assertEqual(revisions[-1]['draft'],'saved revision')
        self.assertEqual(seen[-2:],[('original',[1,2]),('saved revision',[1,2])])
        workflow.generate.assert_not_called()


if __name__=='__main__':
    unittest.main()
