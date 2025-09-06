import face_recognition
import pickle
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class FaceRecognitionSystem:
    def __init__(self, database_path='database/face_database.pkl'):
        """Initialize the face recognition system"""
        self.database_path = database_path
        self.known_encodings = []  # Face features/fingerprints
        self.known_names = []      # Names corresponding to encodings
        
        # Create database directory if it doesn't exist
        os.makedirs(os.path.dirname(database_path), exist_ok=True)
        
        # Try to load existing database
        self.load_database()
    
    def add_person_from_image(self, image_path, person_name):
        """
        Add a person to the recognition database from a single image
        
        Args:
            image_path (str): Path to person's photo
            person_name (str): Name of the person
        
        Returns:
            bool: True if successful, False if no face found
        """
        print(f"Processing image: {image_path}")
        
        try:
            # Load the image
            image = face_recognition.load_image_file(image_path)
            
            # Find face encodings (128-dimensional face "fingerprint")
            encodings = face_recognition.face_encodings(image)
            
            if len(encodings) == 0:
                print(f"  ❌ No face found in {image_path}")
                return False
            elif len(encodings) > 1:
                print(f"  ⚠️  Multiple faces found, using the first one")
            
            # Take the first face encoding
            encoding = encodings[0]
            
            # Add to our database
            self.known_encodings.append(encoding)
            self.known_names.append(person_name)
            
            print(f"  ✅ Added {person_name} to database")
            return True
            
        except Exception as e:
            print(f"  ❌ Error processing {image_path}: {str(e)}")
            return False
    
    def add_person_from_folder(self, folder_path, person_name):
        """
        Add a person using multiple images from a folder
        
        Args:
            folder_path (str): Path to folder containing person's photos
            person_name (str): Name of the person
        """
        if not os.path.exists(folder_path):
            print(f"Folder not found: {folder_path}")
            return
        
        print(f"Adding {person_name} from folder: {folder_path}")
        
        encodings_for_person = []
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        
        # Process each image in the folder
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(image_extensions):
                image_path = os.path.join(folder_path, filename)
                
                try:
                    image = face_recognition.load_image_file(image_path)
                    encodings = face_recognition.face_encodings(image)
                    
                    if encodings:
                        encodings_for_person.append(encodings[0])
                        print(f"  ✅ Processed {filename}")
                    else:
                        print(f"  ❌ No face in {filename}")
                        
                except Exception as e:
                    print(f"  ❌ Error with {filename}: {str(e)}")
        
        if encodings_for_person:
            # Average all encodings for this person (more robust)
            avg_encoding = np.mean(encodings_for_person, axis=0)
            self.known_encodings.append(avg_encoding)
            self.known_names.append(person_name)
            print(f"✅ Added {person_name} with {len(encodings_for_person)} images")
        else:
            print(f"❌ No valid images found for {person_name}")
    
    def save_database(self):
        """Save the face database to disk"""
        data = {
            'encodings': self.known_encodings,
            'names': self.known_names
        }
        
        with open(self.database_path, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"💾 Database saved: {len(self.known_names)} people stored")
    
    def load_database(self):
        """Load the face database from disk"""
        try:
            with open(self.database_path, 'rb') as f:
                data = pickle.load(f)
            
            self.known_encodings = data['encodings']
            self.known_names = data['names']
            
            print(f"📂 Database loaded: {len(self.known_names)} people found")
            
        except FileNotFoundError:
            print("📂 No existing database found. Starting fresh.")
        except Exception as e:
            print(f"❌ Error loading database: {str(e)}")
    
    def recognize_faces_in_image(self, image_path, tolerance=0.6):
        """
        Recognize faces in an image
        
        Args:
            image_path (str): Path to image to analyze
            tolerance (float): How strict the matching is (lower = stricter)
        
        Returns:
            dict: Results with names, locations, and confidence scores
        """
        if len(self.known_encodings) == 0:
            return {"error": "No people in database. Add some faces first!"}
        
        try:
            # Load the image
            image = face_recognition.load_image_file(image_path)
            
            # Find faces and their encodings
            face_locations = face_recognition.face_locations(image)
            face_encodings = face_recognition.face_encodings(image, face_locations)
            
            results = {
                'image_shape': image.shape,
                'faces_found': len(face_locations),
                'identifications': []
            }
            
            # Analyze each face found
            for i, encoding in enumerate(face_encodings):
                # Compare with known faces
                distances = face_recognition.face_distance(self.known_encodings, encoding)
                matches = face_recognition.compare_faces(self.known_encodings, encoding, tolerance)
                
                name = "Unknown"
                confidence = 0.0
                
                if any(matches):
                    # Find the best match
                    best_match_index = np.argmin(distances)
                    if matches[best_match_index]:
                        name = self.known_names[best_match_index]
                        # Convert distance to confidence (0-1)
                        confidence = max(0, 1 - distances[best_match_index])
                
                results['identifications'].append({
                    'face_number': i + 1,
                    'name': name,
                    'confidence': confidence,
                    'location': face_locations[i]  # (top, right, bottom, left)
                })
            
            return results
            
        except Exception as e:
            return {"error": f"Error processing image: {str(e)}"}
    
    def show_recognition_result(self, image_path, tolerance=0.6):
        """
        Recognize faces and display the result visually
        """
        results = self.recognize_faces_in_image(image_path, tolerance)
        
        if 'error' in results:
            print(results['error'])
            return
        
        # Load and display the image
        image = face_recognition.load_image_file(image_path)
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image)
        
        # Draw rectangles and labels for each face
        for identification in results['identifications']:
            name = identification['name']
            confidence = identification['confidence']
            top, right, bottom, left = identification['location']
            
            # Draw rectangle
            rect = plt.Rectangle((left, top), right-left, bottom-top, 
                               fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)
            
            # Add label
            label = f"{name} ({confidence:.2f})" if name != "Unknown" else "Unknown"
            ax.text(left, top-10, label, fontsize=12, 
                   bbox=dict(facecolor='red', alpha=0.8), color='white')
        
        ax.set_title(f'Face Recognition Results - {results["faces_found"]} faces found')
        ax.axis('off')
        plt.tight_layout()
        plt.show()
        
        # Print results
        print(f"\n📊 Recognition Results for {image_path}:")
        print(f"   Faces found: {results['faces_found']}")
        for identification in results['identifications']:
            name = identification['name']
            confidence = identification['confidence']
            print(f"   - {name}: {confidence:.2%} confidence")

# Example usage - Create some test data
def create_sample_photos():
    """Helper function to create sample photo directories"""
    print("Creating sample photo directories...")
    
    sample_people = ['john', 'jane', 'bob']
    
    for person in sample_people:
        person_dir = f'photos/{person}'
        os.makedirs(person_dir, exist_ok=True)
        print(f"Created directory: {person_dir}")
        print(f"  Add {person}'s photos here (jpg, png, etc.)")

if __name__ == "__main__":
    print("Face Recognition System Setup")
    print("=" * 50)
    
    # Create the face recognition system
    fr_system = FaceRecognitionSystem()
    
    # Create sample directories if they don't exist
    create_sample_photos()
    
    print("\nInstructions:")
    print("1. Add photos to the 'photos/person_name/' folders")
    print("2. Run this script again to build the database")
    print("3. Use real_time_recognition.py for live recognition")
    
    # Check if we have any photos to process
    photos_dir = 'photos'
    if os.path.exists(photos_dir):
        people_found = []
        for person_folder in os.listdir(photos_dir):
            person_path = os.path.join(photos_dir, person_folder)
            if os.path.isdir(person_path):
                # Check if folder has images
                images = [f for f in os.listdir(person_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                if images:
                    people_found.append((person_folder, person_path))
        
        if people_found:
            print(f"\nFound photos for {len(people_found)} people. Processing...")
            
            for person_name, person_path in people_found:
                # Add person using all images in their folder
                fr_system.add_person_from_folder(person_path, person_name.title())
            
            # Save the database
            fr_system.save_database()
            
            print("\n🎉 Database created successfully!")
            print("Now you can run: python src/real_time_recognition.py")
            
        else:
            print(f"\n📝 No photos found yet.")
            print("Add some photos first, then run this script again.")
    
    print("\nSetup complete!")