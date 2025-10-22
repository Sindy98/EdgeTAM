import os
import argparse
import numpy as np
import torch
import cv2

from sam2.build_sam import build_sam2_video_predictor
import time
import pickle
import shutil

def setup_device():
    """Set up the computation device and configure PyTorch settings."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    print(f"using device: {device}")

    if device.type == "cuda":
        # use bfloat16 for the entire script
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        # turn on tfloat32 for Ampere GPUs
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    elif device.type == "mps":
        print(
            "\nSupport for MPS devices is preliminary. EdgeTAM is trained with CUDA and might "
            "give numerically different outputs and sometimes degraded performance on MPS. "
            "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
        )
    
    return device


def show_mask(mask, ax, random_color=False, borders=True):
    """Display a mask on the given axis."""
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # Try to smooth contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=375):
    """Display points on the given axis."""
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', 
               s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', 
               s=marker_size, edgecolor='white', linewidth=1.25)


def show_box(box, ax):
    """Display a bounding box on the given axis."""
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', 
                               facecolor=(0, 0, 0, 0), lw=2))


def show_masks(image, masks, scores, point_coords=None, box_coords=None, 
               input_labels=None, borders=True):
    """Display masks with optional points and boxes."""
    for i, (mask, score) in enumerate(zip(masks, scores)):
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        show_mask(mask, plt.gca(), borders=borders)
        if point_coords is not None:
            assert input_labels is not None
            show_points(point_coords, input_labels, plt.gca())
        if box_coords is not None:
            show_box(box_coords, plt.gca())
        if len(scores) > 1:
            plt.title(f"Mask {i+1}, Score: {score:.3f}", fontsize=18)
        plt.axis('off')
        plt.show()


def load_model_and_predictor(checkpoint_path, model_cfg, device):
    """Load the EdgeTAM model and create a predictor."""
    model = build_sam2(model_cfg, checkpoint_path, device=device)
    predictor = SAM2ImagePredictor(model)
    return predictor


def example_single_point_prompt(predictor, image):
    """Example: Selecting objects with a single point prompt."""
    print("=== Single Point Prompt Example ===")
    
    # Set the image
    predictor.set_image(image)
    
    # Choose a point on the truck
    input_point = np.array([[500, 375]])
    input_label = np.array([1])
    
    # Display the point
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    show_points(input_point, input_label, plt.gca())
    plt.axis('on')
    plt.title("Input Point")
    plt.show()
    
    # Predict masks
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True,
    )
    
    # Sort by scores
    sorted_ind = np.argsort(scores)[::-1]
    masks = masks[sorted_ind]
    scores = scores[sorted_ind]
    logits = logits[sorted_ind]
    
    print(f"Generated {masks.shape[0]} masks")
    show_masks(image, masks, scores, point_coords=input_point, 
               input_labels=input_label, borders=True)
    
    return masks, scores, logits


def example_multiple_points_prompt(predictor, image, logits):
    """Example: Using multiple points to specify a specific object."""
    print("=== Multiple Points Prompt Example ===")
    
    # Use multiple foreground points
    input_point = np.array([[500, 375], [1125, 625]])
    input_label = np.array([1, 1])
    
    # Use the best mask from previous prediction as input
    mask_input = logits[np.argmax(logits), :, :]
    
    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        mask_input=mask_input[None, :, :],
        multimask_output=False,
    )
    
    print(f"Generated {masks.shape[0]} masks with multiple points")
    show_masks(image, masks, scores, point_coords=input_point, 
               input_labels=input_label)
    
    return masks, scores


def example_background_point_prompt(predictor, image, logits):
    """Example: Using background points to exclude certain areas."""
    print("=== Background Point Prompt Example ===")
    
    # Use foreground and background points
    input_point = np.array([[500, 375], [1125, 625]])
    input_label = np.array([1, 0])  # 0 = background point
    
    mask_input = logits[np.argmax(logits), :, :]
    
    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        mask_input=mask_input[None, :, :],
        multimask_output=False,
    )
    
    print(f"Generated {masks.shape[0]} masks with background point")
    show_masks(image, masks, scores, point_coords=input_point, 
               input_labels=input_label)
    
    return masks, scores


def example_box_prompt(predictor, image):
    """Example: Using a bounding box prompt."""
    print("=== Box Prompt Example ===")
    
    input_box = np.array([425, 600, 700, 875])
    
    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_box[None, :],
        multimask_output=False,
    )
    
    print(f"Generated {masks.shape[0]} masks with box prompt")
    show_masks(image, masks, scores, box_coords=input_box)
    
    return masks, scores


def example_combined_prompts(predictor, image):
    """Example: Combining points and boxes."""
    print("=== Combined Points and Box Example ===")
    
    input_box = np.array([425, 600, 700, 875])
    input_point = np.array([[575, 750]])
    input_label = np.array([0])  # background point
    
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        box=input_box,
        multimask_output=False,
    )
    
    print(f"Generated {masks.shape[0]} masks with combined prompts")
    show_masks(image, masks, scores, box_coords=input_box, 
               point_coords=input_point, input_labels=input_label)
    
    return masks, scores, logits


def example_batched_prompts(predictor, image):
    """Example: Batched prompt inputs."""
    print("=== Batched Prompts Example ===")
    
    input_boxes = np.array([
        [75, 275, 1725, 850],
        [425, 600, 700, 875],
        [1375, 550, 1650, 800],
        [1240, 675, 1400, 750],
    ])
    
    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )
    
    print(f"Generated {masks.shape[0]} masks in batch")
    
    # Display all masks
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    for mask in masks:
        show_mask(mask.squeeze(0), plt.gca(), random_color=True)
    for box in input_boxes:
        show_box(box, plt.gca())
    plt.axis('off')
    plt.title("Batched Box Prompts")
    plt.show()
    
    return masks, scores


def example_end_to_end_batch(predictor, image):
    """Example: End-to-end batched inference."""
    print("=== End-to-End Batched Inference Example ===")
    
    # Prepare first image and boxes
    image1 = image
    image1_boxes = np.array([
        [75, 275, 1725, 850],
        [425, 600, 700, 875],
        [1375, 550, 1650, 800],
        [1240, 675, 1400, 750],
    ])
    
    # Load second image
    try:
        image2 = Image.open('notebooks/images/groceries.jpg')
        image2 = np.array(image2.convert("RGB"))
        image2_boxes = np.array([
            [450, 170, 520, 350],
            [350, 190, 450, 350],
            [500, 170, 580, 350],
            [580, 170, 640, 350],
        ])
        
        img_batch = [image1, image2]
        boxes_batch = [image1_boxes, image2_boxes]
        
        # Set batch of images
        predictor.set_image_batch(img_batch)
        
        # Predict for batch
        masks_batch, scores_batch, _ = predictor.predict_batch(
            None, None, box_batch=boxes_batch, multimask_output=False
        )
        
        # Display results
        for image, boxes, masks in zip(img_batch, boxes_batch, masks_batch):
            plt.figure(figsize=(10, 10))
            plt.imshow(image)
            for mask in masks:
                show_mask(mask.squeeze(0), plt.gca(), random_color=True)
            for box in boxes:
                show_box(box, plt.gca())
            plt.axis('off')
            plt.title("End-to-End Batch Results")
            plt.show()
        
        return masks_batch, scores_batch
        
    except FileNotFoundError:
        print("Groceries image not found, skipping end-to-end batch example")
        return None, None


def example_batched_point_prompts(predictor, image):
    """Example: Batched point prompts."""
    print("=== Batched Point Prompts Example ===")
    
    # Prepare point prompts for first image
    image1_pts = np.array([
        [[500, 375]],
        [[650, 750]]
    ])
    image1_labels = np.array([[1], [1]])
    
    # Try to load second image for points
    try:
        image2 = Image.open('notebooks/images/groceries.jpg')
        image2 = np.array(image2.convert("RGB"))
        image2_pts = np.array([
            [[400, 300]],
            [[630, 300]],
        ])
        image2_labels = np.array([[1], [1]])
        
        pts_batch = [image1_pts, image2_pts]
        labels_batch = [image1_labels, image2_labels]
        img_batch = [image, image2]
        
        # Predict for batch
        masks_batch, scores_batch, _ = predictor.predict_batch(
            pts_batch, labels_batch, box_batch=None, multimask_output=True
        )
        
        # Select the best single mask per object
        best_masks = []
        for masks, scores in zip(masks_batch, scores_batch):
            best_masks.append(masks[range(len(masks)), np.argmax(scores, axis=-1)])
        
        # Display results
        for image, points, labels, masks in zip(img_batch, pts_batch, labels_batch, best_masks):
            plt.figure(figsize=(10, 10))
            plt.imshow(image)
            for mask in masks:
                show_mask(mask, plt.gca(), random_color=True)
            show_points(points, labels, plt.gca())
            plt.axis('off')
            plt.title("Batched Point Prompts Results")
            plt.show()
        
        return masks_batch, scores_batch
        
    except FileNotFoundError:
        print("Groceries image not found, skipping batched point prompts example")
        return None, None

def createPredictor():
    np.random.seed(3)
    device = setup_device()
   
    checkpoint = "checkpoints/edgetam.pt"
    model_cfg = "edgetam.yaml"

    predictor = build_sam2_video_predictor(model_cfg, checkpoint, device=device)
    return predictor


def getMask(predictor, curimages, initImage, initPoints):
    images = np.array([initImage] + list(curimages))
    inference_state = predictor.init_state(images_ori=images)
    ann_frame_idx = 0  # the frame index we interact with
    ann_obj_id = 1  # give a unique id to each object we interact with (it can be any integers)

    labels = np.array([1]*len(initPoints))  # all positive points
    points = np.array([[xi, yi] for xi, yi in initPoints], np.int32)
    _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=points,
        labels=labels,
    )
    # Collect masks from frame 1 (index 1)
    video_segments = {}
    masks = []
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }
        
        mask = np.zeros_like(images[out_frame_idx], dtype=np.uint8)
        # Visualize segmentation for each frame
        for obj_id, mask in video_segments[out_frame_idx].items():
            mask = np.maximum(mask, mask.astype(np.uint8)[0])
        masks.append(mask)
    return np.array(masks[1:])  # exclude the first frame



def main():


    video_dir = "notebooks/videos/cone_shuffled"
    images = []
    for p in os.listdir(video_dir):
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]:
            img_path = os.path.join(video_dir, p)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
    images = np.array(images)
    predictor = createPredictor()
    masks = getMask(predictor, images[1:], images[0], [(122, 129)])

    video_segments = {}  # video_segments contains the per-frame segmentation results
    for img, mask in zip(images[1:], masks):
        
        mask = mask.astype(np.uint8)[0]
        frame_img = img.copy()
        mask_color = np.zeros_like(frame_img)
        mask_color[:, :, 1] = 255  # green mask
        mask_overlay = cv2.addWeighted(frame_img, 0.7, mask_color * mask[..., None], 0.3, 0)
        cv2.imshow(f"Segmentation Frame Obj", mask_overlay)
        cv2.waitKey(500)  # show for 0.5 seconds


if __name__ == "__main__":
    main()
