# Time the DDQN agent's network calls: as the repo does them vs faster alternatives.
import sys, time, numpy as np
sys.path.insert(0, sys.argv[1])
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from dqn import DQNAgent
a = DQNAgent(8, 17)
x1 = np.random.rand(1, 17).astype("float32"); xb = np.random.rand(100, 17).astype("float32")
a.policy_net.predict(x1, verbose=0); a.policy_net(x1)  # warm-up
def t(f, n):
    s = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - s) / n * 1000
r1 = t(lambda: a.policy_net.predict(x1, verbose=0), 200)
r2 = t(lambda: a.policy_net(x1, training=False), 2000)
r3 = t(lambda: a.policy_net(xb, training=False), 500)
for _ in range(120): a.remember(np.random.rand(17), np.random.randint(8), 0.5, np.random.rand(17), False)
r4 = t(lambda: a.replay(100), 5)
print(f"predict() one sample (repo's act):       {r1:7.2f} ms")
print(f"model(x) one sample (direct call):       {r2:7.2f} ms")
print(f"model(x) batch of 100 in one call:       {r3:7.2f} ms")
print(f"replay(100) as written (200 predicts+fit): {r4:7.1f} ms")
steps = 900 * 10000; ues = 10
print(f"\nAs written, full-trace training (900 ep x 10,000 steps x {ues} UEs):")
act_h = steps * ues * r1 / 1000 / 3600 * 0.99   # ~1% random actions skip the network late in training
rep_h = (steps / 100) * ues * r4 / 1000 / 3600
print(f"  act calls ~{act_h:,.0f} h, replays ~{rep_h:,.0f} h  -> ~{(act_h+rep_h)/24:,.0f} days")
steps2 = 900 * 100
act2 = steps2 * ues * r2 / 1000 / 3600; rep2 = (steps2 / 100) * ues * (2 * r3 + 5) / 1000 / 3600
print(f"Paper-style (900 ep x 100 steps) with direct/batched calls: ~{(act2+rep2)*60:,.1f} min")
