import cv2
import face_recognition
import pickle
import numpy as np

class RealTimeFaceRecognition:
    def __init__(self, database_path='database/face_database.pkl'):
        """Initialize real-time face recognition"""
        self.database_path = database_path
        self.known_encodings = []
        self.known_names = []
        
        # Load the face database
        self.load_database()
        
        # Performance settings
        self.process_this_frame = True
        self.face_locations = []
        self.face_encodings = []
        self.face_names = []
        
        # Recognition settings
        self.tolerance = 0.6
        self.frame_resize_factor = 0.25  # Resize frame for faster processing
    
    def load_database(self):
        """Load face database"""
        try:
            with open(self.database_path, 'rb') as f:
                data = pickle.load(f)
            
            self.known_encodings = data['encodings']
            self.known_names = data['names']
            
            print(f"✅ Loaded database with {len(self.known_names)} people:")
            for name in set(self.known_names):
                count = self.known_names.count(name)
                print(f"   - {name} ({count} encoding{'s' if count > 1 else ''})")
                
        except FileNotFoundError:
            print("❌ No face database found!")
            print("   Please run face_recognition_system.py first to create a database")
        except Exception as e:
            print(f"❌ Error loading database: {str(e)}")
    
    def recognize_face(self, face_encoding):
        """
        Recognize a single face encoding
        
        Args:
            face_encoding: The face encoding to identify
            
        Returns:
            tuple: (name, confidence)
        """
        if len(self.known_encodings) == 0:
            return "No Database", 0.0
        
        # Calculate distances to all known faces
        distances = face_recognition.face_distance(self.known_encodings, face_encoding)
        
        # Find the closest match
        best_match_index = np.argmin(distances)
        best_distance = distances[best_match_index]
        
        # Check if it's within tolerance
        if best_distance <= self.tolerance:
            name = self.known_names[best_match_index]
            confidence = max(0, 1 - best_distance)
            return name, confidence
        else:
            return "Unknown", 0.0
    
    def start_recognition(self):
        """Start the real-time face recognition"""
        # Initialize camera
        video_capture = cv2.VideoCapture(0)
        
        if not video_capture.isOpened():
            print("❌ Error: Could not open camera")
            return
        
        print("🎥 Starting real-time face recognition...")
        print("   Press 'q' to quit")
        print("   Press 's' to take screenshot")
        print("   Press 'r' to reload database")
        
        frame_count = 0
        
        while True:
            # Read frame from camera
            ret, frame = video_capture.read()
            if not ret:
                print("❌ Error reading from camera")
                break
            
            frame_count += 1
            
            # Process every other frame for speed (you can adjust this)
            if frame_count % 2 == 0:
                # Resize frame for faster processing
                small_frame = cv2.resize(frame, (0, 0), 
                                       fx=self.frame_resize_factor, 
                                       fy=self.frame_resize_factor)
                
                # Convert BGR (OpenCV) to RGB (face_recognition)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                
                # Find faces in the current frame
                self.face_locations = face_recognition.face_locations(rgb_small_frame)
                self.face_encodings = face_recognition.face_encodings(rgb_small_frame, self.face_locations)
                
                # Recognize each face
                self.face_names = []
                for face_encoding in self.face_encodings:
                    name, confidence = self.recognize_face(face_encoding)
                    
                    # Add confidence to name if recognized
                    if name != "Unknown" and name != "No Database":
                        display_name = f"{name} ({confidence:.0%})"
                    else:
                        display_name = name
                    
                    self.face_names.append(display_name)
            
            # Draw the results on the full-size frame
            for (top, right, bottom, left), name in zip(self.face_locations, self.face_names):
                # Scale back up face locations (since we resized the frame)
                top = int(top / self.frame_resize_factor)
                right = int(right / self.frame_resize_factor)
                bottom = int(bottom / self.frame_resize_factor)
                left = int(left / self.frame_resize_factor)
                
                # Choose color based on recognition
                if "Unknown" in name or "No Database" in name:
                    color = (0, 0, 255)  # Red for unknown
                else:
                    color = (0, 255, 0)  # Green for recognized
                
                # Draw rectangle around face
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                # Draw label background
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                
                # Draw name
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)
            
            # Add instructions to the frame
            cv2.putText(frame, f"Faces: {len(self.face_locations)} | Press 'q' to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display the frame
            cv2.imshow('Real-time Face Recognition', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save screenshot
                cv2.imwrite(f'screenshot_{frame_count}.jpg', frame)
                print(f"📸 Screenshot saved as screenshot_{frame_count}.jpg")
            elif key == ord('r'):
                # Reload database
                print("🔄 Reloading database...")
                self.load_database()
        
        # Clean up
        video_capture.release()
        cv2.destroyAllWindows()
        print("👋 Face recognition stopped")

# Example usage
if __name__ == "__main__":
    recognizer = RealTimeFaceRecognition()
    
    if len(recognizer.known_encodings) == 0:
        print("\n⚠️  No face database found!")
        print("Please follow these steps:")
        print("1. Add photos to 'photos/person_name/' folders")
        print("2. Run: python src/face_recognition_system.py")
        print("3. Then run this script again")
    else:
        recognizer.start_recognition()