import cv2
import matplotlib.pyplot as plt

class FaceDetector:
    def __init__(self):
        """Initialize the face detector"""
        # Load the pre-trained face detection model
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_faces_in_image(self, image_path):
        """
        Find faces in a single image file
        
        Args:
            image_path (str): Path to image file
        
        Returns:
            tuple: (image_with_boxes, number_of_faces)
        """
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not load image from {image_path}")
            return None, 0
        
        # Convert to RGB for display
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to grayscale (face detection works on grayscale)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        # Parameters: (image, scale_factor, min_neighbors)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        print(f"Found {len(faces)} faces in the image")
        
        # Draw rectangles around each face
        for (x, y, w, h) in faces:
            # Draw rectangle: (image, top_left, bottom_right, color, thickness)
            cv2.rectangle(rgb_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
            # Add text label
            cv2.putText(rgb_image, 'Face Detected', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        return rgb_image, len(faces)
    
    def detect_faces_webcam(self):
        """
        Real-time face detection from webcam
        Press 'q' to quit
        """
        # Initialize camera (0 = default camera)
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Starting face detection. Press 'q' to quit.")
        
        while True:
            # Read frame from camera
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Draw rectangles around faces
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f'Face {len(faces)}', (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show the frame
            cv2.imshow('Face Detection - Press Q to quit', frame)
            
            # Check if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()

# Example usage
if __name__ == "__main__":
    detector = FaceDetector()
    
    print("Face Detection Test")
    print("1. Testing webcam detection...")
    
    # Test with webcam
    detector.detect_faces_webcam()
    
    print("Face detection test completed!")
    
    # Test with image file (uncomment if you have test images)
    # result_image, face_count = detector.detect_faces_in_image('test_images/test1.jpg')
    # if result_image is not None:
    #     plt.figure(figsize=(10, 8))
    #     plt.imshow(result_image)
    #     plt.title(f'Detected {face_count} faces')
    #     plt.axis('off')
    #     plt.show()