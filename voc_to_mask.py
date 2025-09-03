import os
import xml.etree.ElementTree as ET
from tqdm import tqdm
import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import json
import base64



def pascal_voc_to_mask(xml_dir, img_dir, mask_dir, class_name="corrosion"):
    """
    Converts Pascal VOC polygon annotations to segmentation masks.
    
    Args:
        xml_dir: Directory containing Pascal VOC XML files.
        img_dir: Directory containing the original images.
        mask_dir: Directory to save the output masks.
        class_name: The target class to generate masks for.
    """
    os.makedirs(mask_dir, exist_ok=True)

    # Loop over XML files in the annotation directory
    for xml_file in tqdm(os.listdir(xml_dir)):
        if not xml_file.endswith(".xml"):
            continue

        # Parse XML annotation file
        tree = ET.parse(os.path.join(xml_dir, xml_file))
        root = tree.getroot()

        # Get image dimensions
        size = root.find("size")
        width = int(size.find("width").text)
        height = int(size.find("height").text)

        # Create a blank mask (all zeros)
        mask = np.zeros((height, width), dtype=np.uint8)

        # Loop over each object in the annotation file
        for obj in root.findall("object"):
            label = obj.find("name").text
            if label != class_name:
                continue  # Skip objects that do not match the desired class

            # Get polygon points
            polygon = obj.find("polygon")
            if polygon is not None:
                points = []
                no_points = int(len(polygon) / 2)
                for i in range(no_points):
                    x_i = "x" + f"{i+1}"
                    y_i = "y" + f"{i+1}"
                    x = int(float(polygon.find(x_i).text))
                    y = int(float(polygon.find(y_i).text))
                    points.append((x, y))

                # Convert list of points to a numpy array
                points = np.array(points, dtype=np.int32)

                # Reshape points to the correct format for OpenCV (n, 1, 2)
                points = points.reshape((-1, 1, 2))

                # Fill the polygon in the mask
                cv2.fillPoly(mask, [points], color=1)  # 1 for foreground class

            # If no polygon, use bounding box (this part can be skipped or customized)
            # else:
            #     bndbox = obj.find("bndbox")
            #     x_min = int(bndbox.find("xmin").text)
            #     y_min = int(bndbox.find("ymin").text)
            #     x_max = int(bndbox.find("xmax").text)
            #     y_max = int(bndbox.find("ymax").text)
            #     mask[y_min:y_max, x_min:x_max] = 1  # Fill with 1 in the bounding box area

        # Save the mask as a JPG/PNG file (mask should be 0 or 1)
        image_id = os.path.splitext(xml_file)[0]
        mask_path = os.path.join(mask_dir, f"{image_id}.jpg")
        cv2.imwrite(mask_path, mask * 255)  # Save mask (multiply by 255 to make it visible)



def pascal_voc_to_non_mask(xml_dir, img_dir, mask_dir, class_name="corrosion"):
    """
    Converts Pascal VOC polygon annotations to segmentation masks.
    
    Args:
        xml_dir: Directory containing Pascal VOC XML files.
        img_dir: Directory containing the original images.
        mask_dir: Directory to save the output masks.
        class_name: The target class to generate masks for.
    """
    os.makedirs(mask_dir, exist_ok=True)

    # Loop over XML files in the annotation directory
    for xml_file in tqdm(os.listdir(xml_dir)):
        if not xml_file.endswith(".xml"):
            continue

        # Parse XML annotation file
        tree = ET.parse(os.path.join(xml_dir, xml_file))
        root = tree.getroot()

        # Get image dimensions
        size = root.find("size")
        width = int(size.find("width").text)
        height = int(size.find("height").text)

        # Create a blank mask (all white)
        mask = np.full((height, width), 255, dtype=np.uint8)

        # Loop over each object in the annotation file
        for obj in root.findall("object"):
            label = obj.find("name").text
            if label != class_name:
                continue  # Skip objects that do not match the desired class

            # Get polygon points
            polygon = obj.find("polygon")
            if polygon is not None:
                points = []
                no_points = int(len(polygon) / 2)
                for i in range(no_points):
                    x_i = "x" + f"{i+1}"
                    y_i = "y" + f"{i+1}"
                    x = int(float(polygon.find(x_i).text))
                    y = int(float(polygon.find(y_i).text))
                    points.append((x, y))

                # Convert list of points to a numpy array
                points = np.array(points, dtype=np.int32)

                # Reshape points to the correct format for OpenCV (n, 1, 2)
                points = points.reshape((-1, 1, 2))

                # Fill the polygon in the mask
                cv2.fillPoly(mask, [points], color=0)  # 0 for foreground class

            # If no polygon, use bounding box (this part can be skipped or customized)
            # else:
            #     bndbox = obj.find("bndbox")
            #     x_min = int(bndbox.find("xmin").text)
            #     y_min = int(bndbox.find("ymin").text)
            #     x_max = int(bndbox.find("xmax").text)
            #     y_max = int(bndbox.find("ymax").text)
            #     mask[y_min:y_max, x_min:x_max] = 1  # Fill with 1 in the bounding box area

        # Save the mask as a JPG/PNG file (mask should be 0 or 1)
        image_id = os.path.splitext(xml_file)[0]
        mask_path = os.path.join(mask_dir, f"{image_id}.jpg")
        cv2.imwrite(mask_path, mask)  # Save mask (multiply by 255 to make it visible)



def generate_random_blobs(mask, num_blobs=10, max_radius=50):
    """
    Generate random organic-shaped white regions (blobs) in the mask.

    Args:
        mask: The mask image (numpy array).
        num_blobs: Number of random white blobs to generate.
        max_radius: Maximum radius for random blobs.

    Returns:
        Mask with random white blobs added.
    """
    height, width = mask.shape[:2]

    for _ in range(num_blobs):
        # Random center of the blob
        center_x = np.random.randint(0, width)
        center_y = np.random.randint(0, height)
        
        # Random number of points for the shape (10-20 for smoother shape)
        num_points = np.random.randint(10, 20)

        # Generate points around the center
        points = []
        for _ in range(num_points):
            angle = np.random.uniform(0, 2 * np.pi)  # Random angle
            radius = np.random.randint(max_radius // 2, max_radius)  # Random radius
            x = int(center_x + radius * np.cos(angle))
            y = int(center_y + radius * np.sin(angle))
            points.append((x, y))

        # Convert to numpy array, create convex hull for smooth shape
        points = np.array(points, dtype=np.int32)
        hull = cv2.convexHull(points)  # Ensure a smooth closed shape
        cv2.fillPoly(mask, [hull], color=255)  # Fill with white

    return mask


def pascal_voc_to_non_mask_random(xml_dir, img_dir, mask_dir, class_name="corrosion"):
    """
    Converts Pascal VOC polygon annotations to segmentation masks.
    
    Args:
        xml_dir: Directory containing Pascal VOC XML files.
        img_dir: Directory containing the original images.
        mask_dir: Directory to save the output masks.
        class_name: The target class to generate masks for.
    """
    os.makedirs(mask_dir, exist_ok=True)

    # Loop over XML files in the annotation directory
    for xml_file in tqdm(os.listdir(xml_dir)):
        if not xml_file.endswith(".xml"):
            continue

        # Parse XML annotation file
        tree = ET.parse(os.path.join(xml_dir, xml_file))
        root = tree.getroot()

        # Get image dimensions
        size = root.find("size")
        width = int(size.find("width").text)
        height = int(size.find("height").text)

        # Create a blank mask (all black)
        mask = np.full((height, width), 0, dtype=np.uint8)

        # Add random irregular white shapes
        mask = generate_random_blobs(mask, num_blobs=np.random.randint(5, 15))

        # Loop over each object in the annotation file
        for obj in root.findall("object"):
            label = obj.find("name").text
            if label != class_name:
                continue  # Skip objects that do not match the desired class

            # Get polygon points
            polygon = obj.find("polygon")
            if polygon is not None:
                points = []
                no_points = int(len(polygon) / 2)
                for i in range(no_points):
                    x_i = "x" + f"{i+1}"
                    y_i = "y" + f"{i+1}"
                    x = int(float(polygon.find(x_i).text))
                    y = int(float(polygon.find(y_i).text))
                    points.append((x, y))

                # Convert list of points to a numpy array
                points = np.array(points, dtype=np.int32)

                # Reshape points to the correct format for OpenCV (n, 1, 2)
                points = points.reshape((-1, 1, 2))

                # Fill the polygon in the mask
                cv2.fillPoly(mask, [points], color=0)  # 0 for foreground class

            # If no polygon, use bounding box (this part can be skipped or customized)
            # else:
            #     bndbox = obj.find("bndbox")
            #     x_min = int(bndbox.find("xmin").text)
            #     y_min = int(bndbox.find("ymin").text)
            #     x_max = int(bndbox.find("xmax").text)
            #     y_max = int(bndbox.find("ymax").text)
            #     mask[y_min:y_max, x_min:x_max] = 1  # Fill with 1 in the bounding box area

        # Save the mask as a JPG/PNG file (mask should be 0 or 1)
        image_id = os.path.splitext(xml_file)[0]
        mask_path = os.path.join(mask_dir, f"{image_id}.jpg")
        cv2.imwrite(mask_path, mask)  # Save mask (multiply by 255 to make it visible)




def json_to_mask(json_dir, mask_dir, class_name="corrosion"):
    """
    Converts LabelMe polygon annotations to binary segmentation masks.

    Args:
        json_dir: Directory containing LabelMe JSON files.
        mask_dir: Directory to save the output masks.
        class_name: Target class to generate masks for.
    """
    os.makedirs(mask_dir, exist_ok=True)

    for json_file in tqdm(os.listdir(json_dir)):
        if not json_file.endswith(".json"):
            continue

        json_path = os.path.join(json_dir, json_file)
        with open(json_path, "r") as f:
            data = json.load(f)

        height = data.get("imageHeight")
        width = data.get("imageWidth")

        mask = np.zeros((height, width), dtype=np.uint8)

        for shape in data["shapes"]:
            label = shape["label"]
            if label != class_name:
                continue

            points = np.array(shape["points"], dtype=np.int32)
            points = points.reshape((-1, 1, 2))
            cv2.fillPoly(mask, [points], color=1)

        image_id = os.path.splitext(json_file)[0]
        mask_path = os.path.join(mask_dir, f"{image_id}.jpg")
        cv2.imwrite(mask_path, mask * 255)  # Save as binary mask with visible contrast

        # Optional: Print for debug
        # print(f"Saved mask: {mask_path}")
