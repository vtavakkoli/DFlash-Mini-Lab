import unittest
from argparse import Namespace
from pathlib import Path
from run_qwen_v20_v21_all import idle,visible,make_tasks


class LauncherTests(unittest.TestCase):
    def test_allocation_and_idle_filter(self):
        g=[dict(index=0,uuid="GPU-first",memory=100,util=0,active=False),
           dict(index=1,uuid="GPU-second",memory=100,util=0,active=True),
           dict(index=2,uuid="GPU-third",memory=999,util=0,active=False)]
        self.assertEqual([x["index"] for x in visible(g,"GPU-first,2")],[0,2])
        self.assertEqual([x["index"] for x in g if idle(x)],[0])
        self.assertEqual(visible(g,"-1"),[])
        with self.assertRaises(ValueError):
            visible(g,"9")

    def test_full_and_smoke_plans(self):
        a=Namespace(python="python",dtype="float32",train_tokens=1024,teacher_tokens=16384,
                    train_steps=400,calibration_steps=120,mode="full",denoise_steps=2,latent_only=True)
        tasks=make_tasks(a,Path("logs/test"))
        self.assertEqual(tasks[0][0],"v21-train")
        self.assertEqual(len(tasks),10)
        for name,cmd in tasks:
            if name.startswith("v21") and name!="v21-train":
                self.assertIn("--reuse-checkpoint",cmd)
                self.assertIn("--compare-deterministic",cmd)
                self.assertEqual(cmd[cmd.index("--denoise-steps")+1],"2")
        a.mode="smoke"; a.latent_only=False
        tasks=make_tasks(a,Path("logs/test"))
        self.assertEqual(len(tasks),9)
        self.assertEqual(tasks[1][1][tasks[1][1].index("--limit")+1],"2")


if __name__=="__main__":
    unittest.main()
