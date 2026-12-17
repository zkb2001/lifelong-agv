# VI stop10 deep analysis (post P0-B/P0-A/P1 mid)

Probe: wall=90 sim=25000, GREED_SKIP_TRAJ=1 PYTHONHASHSEED=0 GREED_LIVELOCK_MODE=full FACN ckpt.
Ablation: GREED_LAST_TASK_HOLD=0 (same budgets).

## Hunt rows (exact)

| id | hunt done | hunt sim | hunt wall |
|---|---:|---:|---:|
| SYN_11260 | 99 | 80000 | 120.39 |
| SYN_12258 | 99 | 80000 | 122.00 |
| SYN_10096 | 99 | 80000 | 106.58 |
| SYN_10361 | 28 | 80000 | 147.41 |
| SYN_10402 | 99 | 80000 | 97.61 |
| SYN_10613 | 89 | 80000 | 153.55 |
| SYN_11059 | 99 | 80000 | 151.45 |
| SYN_11240 | 99 | 80000 | 139.50 |
| SYN_11236 | 99 | 80000 | 149.88 |
| SYN_11344 | 99 | 80000 | 157.32 |

Priority retests in same hunt: 10760/12755 → OK; 11260/12258 still 99.

## Probe snapshot (default knobs ON)

| id | done | pack/n | freeze_t | LTH# | EU# | MP# | tube | cor | same | last dbg hint |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 10361 | 28 | 122/11 | 905 | 0 | 0 | 0 | 470 | 311 | 0 | nxt=Ironhide n_carry=3 path=3 |
| 10613 | 89 | 164/14 | 6000 | 0 | 0 | 1 | 407 | 86 | 7 | nxt=Bumblebee n_carry=3 path=2 |
| 11260 | 99 | 148/13 | 6802 | 0 | 0 | 3 | 42 | 14 | 2 | nxt=Smokescreen stuck≈17k |
| 12258 | 99 | 157/9 | 6500 | 0 | 1@90 | 0 | 0 | 0 | 0 | nxt=Jazz stuck≈17k |
| 10096 | 99 | 135/11 | 2872 | 217 | 0 | 0 | 0 | 0 | 0 | nxt=None path=15 ghost-advance |
| 10402 | 99 | 151/14 | 2627 | 219 | 0 | 0 | 0 | 0 | 0 | nxt=None path=3 ghost-advance |
| 11059 | 99 | 130/13 | 2975 | 0 | 0 | 0 | 0 | 0 | 0 | nxt=Megatron path=23 stuck≈21k |
| 11240 | 99 | 143/13 | 2872 | 0 | 0 | 0 | 0 | 0 | 0 | nxt=Prowl path=2 |
| 11236 | 99 | 122/13 | 2524 | 0 | 0 | 0 | 0 | 0 | 0 | nxt=Optimus path=2 |
| 11344 | 99 | 172/12 | 5394 | 0 | 0 | 1 | 14 | 1 | 0 | nxt=Jazz path=8 stuck≈19k |

LTH#=0 with blocked path often means **silent endgame-last shove** (no print), not “hold inactive”.
Ghost-advance maps print LTH advance forever with pos frozen.

## Ablation GREED_LAST_TASK_HOLD=0

| id | default | LTH=0 | note |
|---|---|---|---|
| 11344 | VI@99 | **OK@6312** | unstuck@99 then finish — **confirmed regression** |
| 10096 | VI@99 | **OK@3326** | unstuck@99 |
| 10402 | VI@99 | **OK@3230** | unstuck@99 |
| 11059 | VI@99 | **OK@3416** | unstuck@99 |
| 11240 | VI@99 | **OK@3287** | unstuck@99 |
| 11236 | VI@99 | **OK@2959** | unstuck@99 |
| 11260 | VI@99 | **OK@7230** | mid-pack still helps mid; unstuck finishes |
| 12258 | VI@99 | **still VI@99** | unstuck thrash ON↔OFF; Jazz seal persists |

Also: MID_PACK_ESCALATE=0 + LTH on → 11344 OK@10804 (different traj, unstuck at rem=2).
Primary 11344 regressor = **LAST_TASK_HOLD blocking rem=1 unstuck**, not pack-escalate itself.

## Clusters

### A. Early freeze — SYN_10361 (done=28)
- Serial ON once@1383, never OFF. pack=122 **below** mid-pack gate 140.
- Carrier/idle Ironhide on path[0]; mid_same_dest never fires; tube-squat mid-hold forever.
- Lead rotates Bumblebee↔Smokescreen, since_unload>23k.

### B. Mid rem-gap — SYN_10613 (done=89)
- mid-pack-watchdog once@82 → progress to 89, then freeze.
- At rem=11: mid escalate needs rem>20; watchdog needs rem>15; soft endgame needs rem≤10/done≥90.
- **Dead zone rem∈(10,15]** / done≈85–89 with n_carry=3 path seal.

### C. Late-99 LTH-harm (unstuck-fixable) — 7 maps
10096,10402,11059,11240,11236,11260,11344.
- Pad empty (pad_who=None). Failure is path[0] idle seal **or** ghost free-path advance.
- LTH prevents endgame-unstuck@rem=1; RRSC after unstuck finishes quickly.

### D. Late-99 hard seal — SYN_12258
- Motivating map for LTH, but LTH silent shove + unstuck thrash both fail.
- Hound@(14,1)→(12,3), Jazz permanently on path[0], pad free, stuck≈17k.

## Why LAST_TASK_HOLD didn't finish 99s

1. **Hold gate rem≤1 + since≥400** suppresses `endgame-unstuck` (else branch).
2. If path[0] free → `last-task advance` (freeze others, bump lead). On 10096/10402 this runs 200+ times with **pos unchanged** (facing/apply/single-file), never unload.
3. If path[0] blocked → silent `_serial_shove_blocker(..., endgame-last)`. No log. Idle often sealed; shove ineffective; no escalate to evacuate/OFF.
4. Pad occupancy is **not** the dominant issue (pad_who=None on all 10 tails).
5. Carrier-on-path is mid problem (10361/10613); late-99 blockers are mostly **idle** (Jazz/Prowl/Smokescreen/Megatron/Optimus).

## 11344 regression verdict
**REAL.** Prior mid-throat retest OK@8367; hunt VI@99; LTH=0 restores OK@6312 with unstuck@5793.
Do not ship unconditional LAST_TASK_HOLD.
