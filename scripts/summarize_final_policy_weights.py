"""Describe evaluated actor checkpoints without constructing an averaged policy."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import torch

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "results/policy-weight-summary-20261202"
SEEDS = list(range(42, 57))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline = read(REPO / "results/baseline-heldout500-20261112/manifest.json")
    scheduler = read(REPO / "results/scheduler-heldout500-20261112/manifest.json")
    rows, tensor_rows, summaries, means, provenance = [], [], {}, {}, []
    for policy in ("full", "fixed_5", "none", "adaptive", "warm_none"):
        actors = []
        configs = []
        subset = []
        for seed in SEEDS:
            item = (baseline if policy in ("full", "fixed_5", "none") else scheduler)["checkpoints"][f"{seed}/{policy}"]
            path = Path(item["path"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == item["sha256"]
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["config"]["seed"] == seed
            actor = {k:v.double() for k,v in checkpoint["model"].items() if k.startswith("actor.")}
            assert len(actor) == 8 and all(torch.isfinite(v).all() for v in actor.values())
            actors.append(actor)
            configs.append(checkpoint["config"])
            weights = torch.cat([v.flatten() for k,v in actor.items() if "weight" in k])
            biases = torch.cat([v.flatten() for k,v in actor.items() if "bias" in k])
            multiplier = float(checkpoint["packet_multiplier"])
            last_cost = 0.
            if policy == "adaptive":
                log = path.parent / "learning.jsonl"
                records = [json.loads(line) for line in log.read_text().splitlines()]
                final = next(r for r in reversed(records) if r["steps"] == checkpoint["steps"])
                assert abs(final["next_packet_multiplier"]-multiplier) < 1e-12
                last_cost = final["effective_packet_penalty"]
            row = dict(policy=policy, training_seed=seed, selected_steps=checkpoint["steps"],
                actor_parameters=weights.numel()+biases.numel(), weight_elements=weights.numel(),
                bias_elements=biases.numel(), signed_weight_mean=float(weights.mean()),
                absolute_weight_mean=float(weights.abs().mean()), bias_mean=float(biases.mean()),
                packet_multiplier=multiplier,
                adaptive_packet_cost=float(checkpoint["config"]["packet_penalty"])+multiplier if policy=="adaptive" else 0.,
                last_rollout_packet_cost=last_cost)
            rows.append(row)
            subset.append(row)
            provenance.append(dict(policy=policy,seed=seed,path=str(path),sha256=digest))
        assert all(a.keys() == actors[0].keys() for a in actors)
        means[policy] = {}
        for name in actors[0]:
            assert len({tuple(a[name].shape) for a in actors}) == 1
            tensor = torch.stack([a[name] for a in actors]).mean(0)
            means[policy][name] = tensor
            tensor_rows.append(dict(policy=policy, tensor=name, shape=str(list(tensor.shape)),
                element_count=tensor.numel(), elementwise_average_mean=float(tensor.mean()),
                elementwise_average_absolute_mean=float(tensor.abs().mean())))
        stats = {key:dict(mean=mean(r[key] for r in subset), sample_sd=stdev(r[key] for r in subset),
                          minimum=min(r[key] for r in subset), maximum=max(r[key] for r in subset))
                 for key in ("signed_weight_mean","absolute_weight_mean","bias_mean","packet_multiplier","adaptive_packet_cost","last_rollout_packet_cost")}
        coefficient_keys = ("coverage_bonus","success_bonus","collision_penalty","packet_penalty","time_penalty",
                            "distance_penalty","potential_scale","discovery_bonus","training_packet_budget","packet_dual_lr")
        coefficients = {k:dict(mean=mean(c[k] for c in configs), values=sorted({c[k] for c in configs})) for k in coefficient_keys}
        summaries[policy] = dict(seeds=15, actor_parameters=subset[0]["actor_parameters"],
            weight_elements=subset[0]["weight_elements"], bias_elements=subset[0]["bias_elements"],
            statistics=stats, checkpoint_configuration=coefficients)
        assert abs(float(torch.cat([v.flatten() for k,v in means[policy].items() if "weight" in k]).mean())-stats["signed_weight_mean"]["mean"]) < 1e-12
    expected={(r['policy'],str(r['seed'])):r['sha256'] for r in provenance}
    reused=0
    for study in ('scheduler-loss-comparison-20261110','scheduler-team-sizes-zero-loss-20261111'):
        references=read(REPO/'results'/study/'manifest.json')['checkpoints']
        for seed,policies in references.items():
            for policy,item in policies.items():
                assert item['sha256']==expected[policy,str(seed)]
                reused+=1
    ablation=read(REPO/'results/adaptive-communication-ablation-20261112/manifest.json')['checkpoints']
    assert all(item['sha256']==expected['adaptive',str(seed)] for seed,item in ablation.items())
    for name, records in (("per-seed-weight-statistics.csv",rows),("per-tensor-weight-statistics.csv",tensor_rows)):
        with (OUTPUT/name).open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    torch.save(dict(description="Descriptive elementwise actor means across independent seeds; not an evaluated policy.",
                    training_seeds=SEEDS, actor_parameter_means=means),OUTPUT/"actor-parameter-elementwise-means.pt")
    result=dict(training_seeds=SEEDS,checkpoint_count=75,policies=summaries,
        definitions={"signed_weight_mean":"Mean of all actor weight elements, excluding biases; then equal mean over 15 seeds.",
                     "absolute_weight_mean":"Mean absolute original actor weight, then equal mean over seeds; not absolute value of the averaged tensor.",
                     "sample_sd":"Sample standard deviation of the 15 per-seed scalar statistics.",
                     "scope":"Only evaluated actors are summarized. Critic weights, optimizer state and PopArt buffers are excluded. Baseline/none schedules are external; ablation/loss/team tests introduce no new actor weights."},
        checkpoint_provenance=provenance)
    (OUTPUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    saved=torch.load(OUTPUT/"actor-parameter-elementwise-means.pt",weights_only=True)
    assert all(torch.equal(saved['actor_parameter_means'][p][k],v) for p,a in means.items() for k,v in a.items())
    (OUTPUT/'verification.json').write_text(json.dumps(dict(passed=True,selected_checkpoint_hashes=75,
        loss_and_team_checkpoint_references_matched=reused,ablation_checkpoint_references_matched=len(ablation),
        actor_tensor_shapes_verified=True,full_tensor_means_roundtrip_verified=True),indent=2),encoding='utf-8')
    for policy, values in summaries.items():
        print(policy, values['actor_parameters'], {k:v['mean'] for k,v in values['statistics'].items()})
    print('Verified 75 selected checkpoint hashes, actor tensor shapes and saved tensor means.')


if __name__=="__main__":
    main()
