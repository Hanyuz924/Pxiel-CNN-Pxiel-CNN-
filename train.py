from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm
import models as m
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from torchvision.utils import save_image
import math
from torch.optim.lr_scheduler import LambdaLR



@torch.no_grad()
def sample_ce(model, H=32, W=32, B=16, device="cuda"):
    model.eval()
    x = torch.zeros(B,3,H,W, device=device)
    for i in range(H):
        for j in range(W):
            # R
            logits = model(x)
            probs = logits[:,0,i,j,:].softmax(-1)
            x[:,0,i,j] = torch.multinomial(probs, 1).squeeze(-1) / 255.0
            # G
            logits = model(x)
            probs = logits[:,1,i,j,:].softmax(-1)
            x[:,1,i,j] = torch.multinomial(probs, 1).squeeze(-1) / 255.0
            # B
            logits = model(x)
            probs = logits[:,2,i,j,:].softmax(-1)
            x[:,2,i,j] = torch.multinomial(probs, 1).squeeze(-1) / 255.0
    return x.clamp(0,1)

def main():
    ckpt_path_final = "pixelcnn_final.pt"
    ckpt_path_best  = "pixelcnn_best.pt"
    #add rotate 90 to test if the differnt conditional prob give different result 
    #current :   p(x) = p(x1) p(x2|x1).....
    train_transform = transforms.ToTensor()
    val_transform = transforms.ToTensor()
    train_ds = datasets.CIFAR100(
        root= "~/VIT/cifar_100", train=True, download=True, transform=train_transform
    )
    val_ds = datasets.CIFAR100(
        root="~/VIT/cifar_100", train=False, download=True, transform=val_transform
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=8, pin_memory=True)
    test_loader  = DataLoader(val_ds,  batch_size=128, shuffle=False, num_workers=8, pin_memory=True)
    num_epochs = 80

    model = m.PixelCNN(
        in_channels=3,
        hidden_channels=96,
        kernel_size=5,
        total_layers=20,
        color_condition=True,
        classes_per_chan=256
    )



    base_lr = 1e-4
    max_lr  = 5e-4   

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)

    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch

    def lr_lambda(step):
        # step 从 0 开始；线性从 base_lr → max_lr，超过后夹到 max_lr
        t = min(step / max(1, total_steps), 1.0)
        lr = base_lr + (max_lr - base_lr) * t
        return lr / base_lr  # 返回倍率
    scheduler = LambdaLR(optimizer, lr_lambda)


    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA use")
    else:
        device = torch.device("cpu")
        print("CPU  use")
    loss_per_batch, acc_per_batch = [], []
    loss_per_epoch, acc_per_epoch = [], []

    model.to(device)
    for epoch in range(num_epochs):
        model.train()
        epoch_loss_sum = 0.0
        epoch_correct = 0
        epoch_total = 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Train", unit="batch")

        for x, _ in loop:
            x = x.to(device, non_blocking=True)                      # [B,3,32,32] in [0,1]
            tgt = (x*255.0).round().clamp(0,255).to(torch.long)      # [B,3,32,32]

            logits = model(x)                                        # [B,3,32,32,256]
            logits_chfirst = logits.permute(0, 4, 1, 2, 3)           # [B,256,3,32,32]
            loss = F.cross_entropy(logits_chfirst, tgt)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step() 
            with torch.no_grad():
                preds = logits.argmax(dim=-1)                        # [B,3,32,32]
                correct = (preds == tgt).sum().item()
                total = preds.numel()

                epoch_loss_sum += loss.item()
                epoch_correct  += correct
                epoch_total    += total

                loss_per_batch.append(loss.item())
                acc_per_batch.append(correct / total)

                avg_loss = epoch_loss_sum / (loop.n + 1)
                avg_acc  = epoch_correct / max(1, epoch_total)
                lr = optimizer.param_groups[0]["lr"]
                bpd = loss.item() / math.log(2.0)
                ppl = math.exp(loss.item())

            loop.set_postfix(loss=f"{avg_loss:.4f}", bpd=f"{bpd:.3f}",
                            ppl=f"{ppl:.1f}", acc=f"{avg_acc*100:.2f}%",
                            LR=f"{lr:.3e}")

        # ---- 统计 epoch 级指标 ----
        loss_per_epoch.append(epoch_loss_sum / max(1, len(train_loader)))
        acc_per_epoch.append(epoch_correct / max(1, epoch_total))

    samples = sample_ce(model, B=16)
    save_image(samples, "samples.png", nrow=4)  # 保存 4×4 栅格
    print("Saved samples to samples.png")


    pdf_path = "training_metrics_2.pdf"
    with PdfPages(pdf_path) as pdf:
        # Page 1: Loss
        plt.figure()
        plt.plot(range(1, len(loss_per_batch)+1), loss_per_batch, linewidth=1, label="per-batch")
        if len(loss_per_epoch) > 0:
            xs = np.arange(1, len(loss_per_epoch)+1) * len(train_loader)
            plt.plot(xs, loss_per_epoch, "o-", label="per-epoch")
        plt.title("Training Loss")
        plt.xlabel("Batch")
        plt.ylabel("Cross-Entropy Loss")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
        pdf.savefig(); plt.close()

        # Page 2: Accuracy
        plt.figure()
        plt.plot(range(1, len(acc_per_batch)+1), acc_per_batch, linewidth=1, label="per-batch")
        if len(acc_per_epoch) > 0:
            xs = np.arange(1, len(acc_per_epoch)+1) * len(train_loader)
            plt.plot(xs, acc_per_epoch, "o-", label="per-epoch")
        plt.title("Training Pixel-wise Accuracy")
        plt.xlabel("Batch")
        plt.ylabel("Accuracy")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
        pdf.savefig(); plt.close()

    print(f"Saved metrics to {pdf_path}")
    torch.save({"model": model.state_dict(),
            "epoch": num_epochs}, ckpt_path_final)
    print(f"saved to {ckpt_path_final}")


if __name__ == "__main__":
    main()