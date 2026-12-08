#Создание модели по фото (модель 1)
import torch 
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from torchvision import transforms as tr
"""
torch - Библиотека для нейронки, где:
nn - сама нейронка, 
optim - оптимизация, 
DataLoader - даёт нейронками кушать не по одной картинке, а пачкми,
random_split - делит дадасеты на обучалку и на проверку,
datasets - создание датасетов, от сюда нейронка берёт картинки,
transforms (tr) - трансформация картинок в нужные нам размеры и т.д.,
models - Готовые модели, которые я использую)
"""

DATA_directories = 'dataset'
MODEL_path = 'dog_cat_model.pth'
N_epoh = 10
N_batch_size = 16
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
'''
DATA_directories - директория с картинками
MODEL_path - куда сохраняются модель
N_epoh - кол-во эпох для обучения
N_batch_size - размер пакета, который нейронка кушает за раз
device - устройство, на котором будет обучаться модель (У меня NVIDIA так что будет cuba)
'''
print('mc1')
transIMG = tr.Compose([
    tr.Resize((224,224)), 
    tr.ToTensor(), 
    tr.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
'''
Взято с https://docs.pytorch.org/vision/stable/transforms.html
Т.к. использую уже обученную нейронку и дообучаю сам, то стандарт у фотки должен быть такой же, как у тех фоток, на которых обучался ResNet
ToTensor нужен для превращения картинки в Тензор (масив чисел)
'''

def bild_model(num_classes): #Воспользовался нейронкой ResNet18, так как с нуля обучать будет проблемно
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def train(): #основное обучение нейронки
    dataset = datasets.ImageFolder(DATA_directories, transform=transIMG)
    classes = dataset.classes
    # ImageFolder видит папки в dataset и даёт каждой свой ID

    n_train = int(0.7 * len(dataset))
    train_set, val_set = random_split(dataset, [n_train, len(dataset) - n_train], generator = torch.Generator().manual_seed(42))
    #Даю нейронке обучатся на 70% фотках, а на остальных 30% проверять себя

    train_loader = DataLoader(train_set, batch_size=N_batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=N_batch_size)
    '''
    shuffle нужен только для обучения, т.к. перемешивает картинки для того, чтобы нейронка не заучила картинки втупую
    train - обучение
    Val - Валидация (проверка)
    '''

    model = bild_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    '''
    model - строит модель благодаря -42- строке
    criterion - проверяет правильность ответов нейронки
    optimizer - переучивает ошибки
    '''

    for epoch in range(N_epoh): # пошла прогонка N эпох
        # Обучение
        model.train()
        run_loss = 0.0
        for imag, labels in train_loader:
            imag, labels = imag.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imag), labels)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()
        '''
        run_loss - кол-во ошибок
        loss - считает каждую ошибку, чтобы потом прибавить к run_loss, а также считаем силу ошибку через backward
        '''

        # Разбор полётов
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imag, labels in val_loader:
                imag, labels = imag.to(device), labels.to(device)
                preds = model(imag).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            
        print(f"Эпоха {epoch + 1}/{N_epoh} | Ошибки: {run_loss / len(train_loader):.4f} "f"| точность на разборе полётов: {correct / total:.1%}")

    torch.save({"state_dict": model.state_dict(), "classes": classes}, MODEL_path)
    print(f"Нейросеть сохранена: {MODEL_path}\nКлассы: {classes}")

if __name__ == "__main__":
    train()