function H = Fair_SC_unnormalized(adj,k,sensitive)

n = size(adj, 1);

sens_unique=unique(sensitive);
h = length(sens_unique);
sens_unique=reshape(sens_unique,[1,h]);

sensitiveNEW=sensitive;

temp=1;
for ell=sens_unique
    sensitiveNEW(sensitive==ell)=temp;
    temp=temp+1;
end
    
F=zeros(n,h-1);

for ell=1:(h-1)
    temp=(sensitiveNEW == ell);
    F(temp,ell)=1; 
    groupSize = sum(temp);
    F(:,ell) = F(:,ell)-groupSize/n;
end


degrees = sum(adj, 1);
D = diag(degrees);
L = D-adj;

Z = null(F');

Msymm=Z'*L*Z;
Msymm=(Msymm+Msymm')/2;

[V, D] = eig(Msymm);

Y = V(:, 1:k);

H = Z*Y;


end

