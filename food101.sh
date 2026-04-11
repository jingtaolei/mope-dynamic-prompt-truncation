mkdir -p logs/food101

# Fixed seed for reproducibility


for SEED in 42 43 44 45 46 20 21 22 23 19 89 64; do
    echo "Running with (seed ${SEED}) on GPU 0"
    
    CUDA_VISIBLE_DEVICES=0 

    python main_classify.py --exp_name full_imdb --use_vpt --use_pbert --fuse_method mope \
    --backbone vitb --train_instructor --dataset food --prompt_length 6 --moe_n_experts 4 --random-seed ${SEED} \
    --t_prompt_length 4 --lr_vis 4e-4 --lr_text 5e-4  --w_imp 0.01 --use_instruct \
        > logs/food101/food101_seed${SEED}.log 2>&1
    
    echo "Completed run in food101 with seed ${SEED}."
done

echo "All experiments completed."