"""Shared constants: label space, dataset folder names, model registry."""

# (index, crop, class name, PlantVillage folder, PlantDoc folder)
SHARED_CLASSES = [
    (0, "Apple", "Scab", "Apple___Apple_scab", "Apple Scab Leaf"),
    (1, "Apple", "Cedar apple rust", "Apple___Cedar_apple_rust", "Apple rust leaf"),
    (2, "Apple", "Healthy", "Apple___healthy", "Apple leaf"),
    (3, "Bell pepper", "Bacterial spot", "Pepper,_bell___Bacterial_spot", "Bell_pepper leaf spot"),
    (4, "Bell pepper", "Healthy", "Pepper,_bell___healthy", "Bell_pepper leaf"),
    (5, "Blueberry", "Healthy", "Blueberry___healthy", "Blueberry leaf"),
    (6, "Cherry", "Healthy", "Cherry_(including_sour)___healthy", "Cherry leaf"),
    (7, "Corn", "Gray leaf spot", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn Gray leaf spot"),
    (8, "Corn", "Common rust", "Corn_(maize)___Common_rust_", "Corn rust leaf"),
    (9, "Corn", "Northern leaf blight", "Corn_(maize)___Northern_Leaf_Blight", "Corn leaf blight"),
    (10, "Grape", "Black rot", "Grape___Black_rot", "grape leaf black rot"),
    (11, "Grape", "Healthy", "Grape___healthy", "grape leaf"),
    (12, "Peach", "Healthy", "Peach___healthy", "Peach leaf"),
    (13, "Potato", "Early blight", "Potato___Early_blight", "Potato leaf early blight"),
    (14, "Potato", "Late blight", "Potato___Late_blight", "Potato leaf late blight"),
    (15, "Raspberry", "Healthy", "Raspberry___healthy", "Raspberry leaf"),
    (16, "Soybean", "Healthy", "Soybean___healthy", "Soyabean leaf"),
    (17, "Squash", "Powdery mildew", "Squash___Powdery_mildew", "Squash Powdery mildew leaf"),
    (18, "Strawberry", "Healthy", "Strawberry___healthy", "Strawberry leaf"),
    (19, "Tomato", "Bacterial spot", "Tomato___Bacterial_spot", "Tomato leaf bacterial spot"),
    (20, "Tomato", "Early blight", "Tomato___Early_blight", "Tomato Early blight leaf"),
    (21, "Tomato", "Late blight", "Tomato___Late_blight", "Tomato leaf late blight"),
    (22, "Tomato", "Leaf mold", "Tomato___Leaf_Mold", "Tomato mold leaf"),
    (23, "Tomato", "Septoria leaf spot", "Tomato___Septoria_leaf_spot", "Tomato Septoria leaf spot"),
    (24, "Tomato", "Mosaic virus", "Tomato___Tomato_mosaic_virus", "Tomato leaf mosaic virus"),
    (25, "Tomato", "Yellow leaf curl virus", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato leaf yellow virus"),
    (26, "Tomato", "Healthy", "Tomato___healthy", "Tomato leaf"),
]
NUM_SHARED = len(SHARED_CLASSES)
PV_TO_SHARED = {pv: i for i, _, _, pv, _ in SHARED_CLASSES}
PD_TO_SHARED = {pd.lower(): i for i, _, _, _, pd in SHARED_CLASSES}

# PlantWild folder names are matched by keyword sets (all keywords must appear in the
# normalised folder name). Unmatched folders are written to pw_mapping_review.csv:
# inspect it and add aliases here before running the experiments.
PW_KEYWORDS = {
    0: [("apple", "scab")],
    1: [("apple", "rust")],
    2: [("apple", "leaf")],          # healthy: only if no disease word present (see prepare_data)
    3: [("pepper", "bacterial"), ("pepper", "spot")],
    4: [("pepper", "leaf")],
    5: [("blueberry", "leaf")],
    6: [("cherry", "leaf")],
    7: [("corn", "gray"), ("corn", "grey"), ("maize", "gray"), ("corn", "cercospora")],
    8: [("corn", "rust"), ("maize", "rust")],
    9: [("corn", "blight"), ("maize", "blight")],
    10: [("grape", "black", "rot")],
    11: [("grape", "leaf")],
    12: [("peach", "leaf")],
    13: [("potato", "early", "blight")],
    14: [("potato", "late", "blight")],
    15: [("raspberry", "leaf")],
    16: [("soybean", "leaf"), ("soyabean", "leaf")],
    17: [("squash", "powdery")],
    18: [("strawberry", "leaf")],
    19: [("tomato", "bacterial")],
    20: [("tomato", "early", "blight")],
    21: [("tomato", "late", "blight")],
    22: [("tomato", "mold"), ("tomato", "mould")],
    23: [("tomato", "septoria")],
    24: [("tomato", "mosaic")],
    25: [("tomato", "yellow"), ("tomato", "curl")],
    26: [("tomato", "leaf")],
}
HEALTHY_IDS = {2, 4, 5, 6, 11, 12, 15, 16, 18, 26}
DISEASE_WORDS = ("scab", "rust", "spot", "blight", "rot", "mold", "mould", "mildew",
                 "virus", "mosaic", "curl", "septoria", "bacterial", "mite", "esca",
                 "scorch", "cercospora", "spider", "canker", "anthracnose", "wilt")

CASSAVA_CLASSES = ["cbb", "cbsd", "cgm", "cmd", "healthy"]

# Short name -> timm model name
MODELS = {
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "vit_b16": "vit_base_patch16_224",
    "deit_tiny": "deit_tiny_patch16_224",
    "effnet_lite0": "tf_efficientnet_lite0",
    "mnv3_large": "mobilenetv3_large_100",
    "efficientformer_l1": "efficientformer_l1",
    "mobilevit_s": "mobilevit_s",
    "mobilevit_xs": "mobilevit_xs",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
