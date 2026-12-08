/* Flat polygon Laplace integrals for the common GPU kernel layer. */

#ifdef NGS_GPU_CPU
using std::atan2, std::fabs, std::log, std::sqrt;
#endif

struct PolygonVec
{
  REAL x, y, z;
  GPU_FUNC PolygonVec operator- (PolygonVec b) const { return {x-b.x,y-b.y,z-b.z}; }
  GPU_FUNC PolygonVec operator+ (PolygonVec b) const { return {x+b.x,y+b.y,z+b.z}; }
  GPU_FUNC PolygonVec operator* (REAL a) const { return {a*x,a*y,a*z}; }
  GPU_FUNC REAL Dot (PolygonVec b) const { return x*b.x+y*b.y+z*b.z; }
  GPU_FUNC PolygonVec Cross (PolygonVec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
};

GPU_FUNC PolygonVec ReadPolygonVec (GLOBAL_PTR(const REAL) data, uint i)
{
  return {data[3*i],data[3*i+1],data[3*i+2]};
}

GPU_FUNC REAL PolygonSign (REAL x)
{
  return REAL((x > 0) - (x < 0));
}

GPU_FUNC REAL PolygonLog (REAL x, REAL y, REAL z, REAL r)
{
  if (x >= 0) return log(r+x);
  REAL rho2 = y*y+z*z;
  return rho2 == 0 ? REAL(0) : log(rho2)-log(r-x);
}

GPU_FUNC REAL PolygonAngle (REAL x, REAL z)
{
  return z == 0 ? REAL(0) : PolygonSign(z)*atan2(x,fabs(z));
}

GPU_FUNC REAL PolygonInverseMoment (REAL x, REAL y, REAL z, REAL r)
{
  if (z == 0) return REAL(0);
  if (y == 0) return PolygonSign(z)*x/(fabs(z)*r);
  return PolygonSign(z)/y*atan2(y*x,fabs(z)*r);
}

GPU_FUNC REAL PolygonMoment (REAL x, REAL y, REAL z, REAL r)
{
  if (z == 0) return REAL(0);
  return y*PolygonSign(z)*atan2(x*y,fabs(z)*r)+z*PolygonLog(x,y,z,r);
}

GPU_FUNC PolygonVec PolygonGradient (REAL x, REAL y, REAL z)
{
  REAL r = sqrt(x*x+y*y+z*z);
  REAL den = x*x+z*z;
  REAL factor = den == 0 ? REAL(0) : (r-y)/den;
  return {z*factor, PolygonAngle(x,z)-y*PolygonInverseMoment(x,y,z,r),
          x*factor-PolygonLog(x,y,z,r)};
}

GPU_FUNC REAL PolygonPotential (REAL x, REAL y, REAL z, int operation)
{
  REAL r = sqrt(x*x+y*y+z*z);
  REAL angle = PolygonAngle(x,z);
  return operation == 2
    ? y*PolygonInverseMoment(x,y,z,r)-PolygonSign(y)*angle
    : PolygonMoment(x,y,z,r)-y*angle;
}

KERNEL(laplace_polygon, GLOBAL_IN(REAL, vertices), GLOBAL_IN(uint, offsets),
       GLOBAL_IN(uint, polygons), GLOBAL_IN(REAL, points), GLOBAL_IN(REAL, normals),
       GLOBAL(REAL, result), VALUE(uint, count), VALUE(int, operation))
{
  uint pair = GLOBAL_ID_X;
  if (pair >= count) return;
  uint polygon = polygons[pair];
  uint start = offsets[polygon], size = offsets[polygon+1]-start;
  PolygonVec base = ReadPolygonVec(vertices,start);
  PolygonVec n = (ReadPolygonVec(vertices,start+1)-base).Cross(ReadPolygonVec(vertices,start+2)-base);
  PolygonVec point = ReadPolygonVec(points,pair);
  bool reverse = operation == 2 ? n.Dot(ReadPolygonVec(normals,polygon)) > 0 : n.Dot(point-base) < 0;
  n = n*((reverse ? REAL(-1) : REAL(1))/sqrt(n.Dot(n)));
  PolygonVec gradient = {0,0,0};
  REAL sum = 0;
  PolygonVec a = base;
  for (uint i = 1; i <= size; i++)
    {
      uint j = i == size ? 0 : (reverse ? size-i : i);
      PolygonVec b = ReadPolygonVec(vertices,start+j);
      PolygonVec edge = b-a;
      REAL length = sqrt(edge.Dot(edge));
      PolygonVec tangent = edge*(REAL(1)/length);
      PolygonVec normal = operation == 1 ? tangent.Cross(n) : n.Cross(tangent);
      PolygonVec delta = point-a;
      REAL x = delta.Dot(tangent), y = delta.Dot(n), z = delta.Dot(normal);
      if (operation == 1)
        {
          PolygonVec g = PolygonGradient(length-x,y,z)-PolygonGradient(-x,y,z);
          gradient = gradient+tangent*g.x+n*g.y+normal*g.z;
        }
      else
        sum += PolygonPotential(length-x,y,z,operation)-PolygonPotential(-x,y,z,operation);
      a = b;
    }
  const REAL scale = REAL(0.079577471545947667884441881686257);
  if (operation == 1)
    {
      result[3*pair] = scale*gradient.x;
      result[3*pair+1] = scale*gradient.y;
      result[3*pair+2] = scale*gradient.z;
    }
  else
    result[pair] = scale*sum;
}

/* Density is a + b dot (source-base), with base the first polygon vertex.
   On the face, grad_s |x-s| = (s-projection(x))/|x-s|. Integration by
   parts gives the constant layer times density(projection(x)) plus the
   edge integral of distance times the outward conormal dotted with b. */
KERNEL(laplace_polygon_affine, GLOBAL_IN(REAL, vertices), GLOBAL_IN(uint, offsets),
       GLOBAL_IN(uint, polygons), GLOBAL_IN(REAL, points), GLOBAL_IN(REAL, density),
       GLOBAL(REAL, result), VALUE(uint, count), VALUE(int, gradient))
{
  uint pair = GLOBAL_ID_X;
  if (pair >= count) return;
  uint polygon = polygons[pair];
  uint start = offsets[polygon], size = offsets[polygon+1]-start;
  PolygonVec base = ReadPolygonVec(vertices,start);
  PolygonVec n = (ReadPolygonVec(vertices,start+1)-base).Cross(ReadPolygonVec(vertices,start+2)-base);
  PolygonVec point = ReadPolygonVec(points,pair);
  bool reverse = n.Dot(point-base) < 0;
  n = n*((reverse ? REAL(-1) : REAL(1))/sqrt(n.Dot(n)));
  PolygonVec slope = {density[4*polygon+1],density[4*polygon+2],density[4*polygon+3]};
  slope = slope-n*slope.Dot(n);
  REAL level = density[4*polygon]+slope.Dot(point-base);
  PolygonVec edge_gradient = {0,0,0}, constant_gradient = {0,0,0};
  REAL constant_value = 0, edge_value = 0;
  PolygonVec a = base;
  for (uint i = 1; i <= size; i++)
    {
      uint j = i == size ? 0 : (reverse ? size-i : i);
      PolygonVec b = ReadPolygonVec(vertices,start+j);
      PolygonVec edge = b-a;
      REAL length = sqrt(edge.Dot(edge));
      PolygonVec tangent = edge*(REAL(1)/length);
      PolygonVec outward = tangent.Cross(n);
      PolygonVec delta = point-a;
      REAL x = delta.Dot(tangent), y = delta.Dot(n), z = delta.Dot(outward);
      REAL u0 = -x, u1 = length-x;
      constant_value += PolygonPotential(u1,y,-z,0)-PolygonPotential(u0,y,-z,0);
      if (gradient && level != 0)
        {
          PolygonVec g = PolygonGradient(u1,y,z)-PolygonGradient(u0,y,z);
          constant_gradient = constant_gradient+tangent*g.x+n*g.y+outward*g.z;
        }

      REAL factor = slope.Dot(outward);
      if (factor != 0)
        {
          REAL rho2 = y*y+z*z;
          REAL r0 = sqrt(u0*u0+rho2), r1 = sqrt(u1*u1+rho2);
          REAL inverse_integral = 0;
          if (rho2 != 0)
            inverse_integral = PolygonLog(u1,y,z,r1)-PolygonLog(u0,y,z,r0);
          if (gradient)
            edge_gradient = edge_gradient+((n*y+outward*z)*inverse_integral-tangent*(r1-r0))*factor;
          else
            edge_value += factor*REAL(0.5)*(u1*r1-u0*r0+rho2*inverse_integral);
        }
      a = b;
    }
  const REAL scale = REAL(0.079577471545947667884441881686257);
  if (gradient)
    {
      PolygonVec g = (constant_gradient*level+slope*constant_value+edge_gradient)*scale;
      result[3*pair] = g.x;
      result[3*pair+1] = g.y;
      result[3*pair+2] = g.z;
    }
  else
    result[pair] = scale*(level*constant_value+edge_value);
}
