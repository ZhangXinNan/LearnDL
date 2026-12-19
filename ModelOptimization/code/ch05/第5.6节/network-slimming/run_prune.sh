#python3 simpleconv5prune.py --percent 0.1 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar 
#python3 simpleconv5prune.py --percent 0.2 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar  
#python3 simpleconv5prune.py --percent 0.3 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar 
#python3 simpleconv5prune.py --percent 0.4 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar 
#python3 simpleconv5prune.py --percent 0.5 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar 
#python3 simpleconv5prune.py --percent 0.6 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar 
#python3 simpleconv5prune.py --percent 0.7 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar  
#python3 simpleconv5prune.py --percent 0.8 --save results/simpleconv5/noregu/pruned --model results/simpleconv5/noregu/checkpoint/model_best.pth.tar

python3 resprune.py --percent 0.1 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20
python3 resprune.py --percent 0.2 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20 
python3 resprune.py --percent 0.3 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20
python3 resprune.py --percent 0.4 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20
python3 resprune.py --percent 0.5 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20
python3 resprune.py --percent 0.6 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20
python3 resprune.py --percent 0.7 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20 
python3 resprune.py --percent 0.8 --save results/resnet18/noregu/pruned --model results/resnet18/noregu/checkpoint/model_best.pth.tar --depth=20
