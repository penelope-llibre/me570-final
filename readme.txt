------------------------------------------------------------------------------------
ME570 - Flow Matching Steering with Control Barrier Functions
------------------------------------------------------------------------------------
Compares A*, Conditional Flow Matching (CFM), and CBF-corrected CFM in 2D obstacle environments.

SETUP (run all commands from the project folder)
EK505 environment. Install NumPy, Matplotlib, PyTorch, CVXPY, OSQP and pytest.

FINAL MODEL (T=10, 50 waypoints, obstacle gap=1.0) RUN THESE COMMANDS
The datasets and trained checkpoints are included in the files; you do not have to rerun the training (feel free to). Make sure to change --data-dir to a new directory. These are the two I used;

python generate_data.py --num-samples 10000 --seed 99 --waypoints 50 --min-obstacle-gap 1 --output data/expert_10000_seed99_N50_gap1
python train.py --data-dir data/expert_10000_seed99_N50_gap1 --output checkpoints/cfm_seed99_T10_N50_gap1 --horizon 10 --epochs 150 --batch-size 128 --lr 0.001 --hidden-width 512 --hidden-layers 4 --seed 99 --threads 2 --device cpu


------------------------------------------------------------------------------------
DEMOS AND SINGLE TRIALS
------------------------------------------------------------------------------------
python main.py --seed 7 --obstacles 5
RUNS A*

python main.py --scenario detour
EXAMPLE DETOUR SCENARIO

python main.py --scenario blocked
EXAMPLE NO PATH SCENARIO

python inference.py --checkpoint checkpoints/cfm_seed99_T10_N50_gap1/best.pt --scenario random --environment-seed 205 --obstacles 5 --seed 99 --steps 100 --output results/cfm_205
BEST COMMAND FOR SEEING HOW CFM EVOLVES OVER TIME

python safe_inference.py --checkpoint checkpoints/cfm_seed99_T10_N50_gap1/best.pt --scenario random --environment-seed 205 --obstacles 5 --seed 99 --steps 100 --alpha 2.5 --velocity-scale 1.0 --backend cvxpy --output results/paired_205
COMMAND FOR CBF-CFM, USED IN FINAL EXAMPLE GRAPHS!


FINAL BATCH EXPERIMENT (500 environments, five obstacles, 1500 planner runs)
python batch_experiments_segments.py --checkpoint checkpoints/cfm_seed99_T10_N50_gap1/best.pt --trials-per-count 500 --obstacle-counts 5 --steps 100 --alphas 5 --gains 1 --backend active_set --min-obstacle-gap 1 --output results/segments_500
For a small test use --trials-per-count 2 and a new output directory. Omit --obstacle-counts 5 to test counts 1 through 5. No retries are used. Results include successful and unsuccessful returned paths, CSV statistics and PNG/PDF graphs in the output folder.
Regenerate graphs without rerunning trials:
python batch_experiments_segments.py --output results/segments_500 --plots-only
