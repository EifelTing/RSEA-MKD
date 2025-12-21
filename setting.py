# cifar100_teacher_model_name = [
#     'vgg13-0', 'vgg13-1', 'vgg13-2',
#
# ]
#
#
# # ------------- teacher net --------------------#
# teacher_model_path_dict = {
#     'vgg13-0': 'save/CAMKD/teachers/models/vgg13_cifar100_lr_0.05_decay_0.0005_trial_0/vgg13_best.pth',
#     'vgg13-1': 'save/CAMKD/teachers/models/vgg13_cifar100_lr_0.05_decay_0.0005_trial_1/vgg13_best.pth',
#     'vgg13-2': 'save/CAMKD/teachers/models/vgg13_cifar100_lr_0.05_decay_0.0005_trial_2/vgg13_best.pth',
#     # 'cifar100-wrn_40_2-3': 'save/CAMKD/teachers/models/wrn_40_2_cifar100_lr_0.05_decay_0.0005_trial_3/wrn_40_2_best.pth',
# }

cifar100_teacher_model_name = [
    'cifar100-resnet32x4-0', 'cifar100-resnet32x4-1', 'cifar100-resnet32x4-2',
]

# ------------- teacher net --------------------#
teacher_model_path_dict = [
    'save/multi_teacher_models/resnet32x4_1/resnet32x4_best.pth',
    'save/multi_teacher_models/resnet32x4_3/resnet32x4_best.pth',
    'save/multi_teacher_models/resnet32x4_vanilla/resnet32x4_best.pth',
]


# cifar100_teacher_model_name = [
#     'cifar100-wrn_40_2-0', 'cifar100-wrn_40_2-1', 'cifar100-wrn_40_2-2',
# ]
#
# # ------------- teacher net --------------------#
# teacher_model_path_dict = {
#     'cifar100-wrn_40_2-0': 'save/CAMKD/teachers/models/wrn_40_2_cifar100_lr_0.05_decay_0.0005_trial_0/wrn_40_2_best.pth',
#     'cifar100-wrn_40_2-1': 'save/CAMKD/teachers/models/wrn_40_2_cifar100_lr_0.05_decay_0.0005_trial_1/wrn_40_2_best.pth',
#     'cifar100-wrn_40_2-2': 'save/CAMKD/teachers/models/wrn_40_2_cifar100_lr_0.05_decay_0.0005_trial_2/wrn_40_2_best.pth',
# }