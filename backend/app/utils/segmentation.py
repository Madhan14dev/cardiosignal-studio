CLASS_NAMES = {
    0: "Background",
    1: "P-wave",
    2: "QRS",
    3: "T-wave"
}


def mask_to_regions(mask):

    regions = []

    if len(mask) == 0:
        return regions

    current_class = mask[0]

    start = 0

    for i in range(1, len(mask)):

        if mask[i] != current_class:

            if current_class != 0:

                regions.append({

                    "class":
                        CLASS_NAMES[
                            int(current_class)
                        ],

                    "start":
                        int(start),

                    "end":
                        int(i - 1)
                })

            current_class = mask[i]

            start = i

    # ==========================================
    # LAST REGION
    # ==========================================

    if current_class != 0:

        regions.append({

            "class":
                CLASS_NAMES[
                    int(current_class)
                ],

            "start":
                int(start),

            "end":
                int(len(mask) - 1)
        })

    return regions