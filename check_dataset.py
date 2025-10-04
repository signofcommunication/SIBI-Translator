import os
     import cv2
     import matplotlib.pyplot as plt

     # Path ke folder dataset
     dataset_path = 'data/train/'

     # Cek jumlah gambar per kelas
     classes = sorted(os.listdir(dataset_path))
     for cls in classes:
         num_images = len(os.listdir(os.path.join(dataset_path, cls)))
         print(f'Kelas {cls}: {num_images} gambar')

     # Tampilkan contoh gambar
     example_img_path = os.path.join(dataset_path, classes[0], os.listdir(os.path.join(dataset_path, classes[0]))[0])
     img = cv2.imread(example_img_path)
     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
     plt.imshow(img_rgb)
     plt.title(f'Contoh dari kelas {classes[0]}')
     plt.show()
